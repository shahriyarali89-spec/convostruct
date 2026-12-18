
const $ = (id) => document.getElementById(id);

const form = $("question-form");
const input = $("question");
const sendButton = $("ask-button");
const messages = $("chat-messages");
const welcome = $("welcome");
const chatScroll = $("chat-scroll");

const chatView = $("chat-view");
const sourceView = $("source-view");
const aboutView = $("about-view");

const pageTitle = $("page-title");
const pageEyebrow = $("page-eyebrow");

const chatNav = $("chat-nav");
const sourceNav = $("source-nav");
const aboutNav = $("about-nav");

const sourceFilename = $("source-filename");
const sourceMetadata = $("source-metadata");
const sourceContent = $("source-content");
const sourceContentCard = $("source-content-card");
const toggleSource = $("toggle-source");
const toast = $("toast");

let busy = false;
let sourceLoaded = false;
let sourceText = "";
let toastTimer;

// ------------------------------
// Toast notification
// ------------------------------

function showToast(message) {
    toast.textContent = message;
    toast.hidden = false;

    clearTimeout(toastTimer);

    toastTimer = setTimeout(() => {
        toast.hidden = true;
    }, 3000);
}

// ------------------------------
// Escape HTML safely
// ------------------------------

function escapeHTML(text) {
    return String(text).replace(/[&<>"']/g, (char) => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;",
    })[char]);
}

// ------------------------------
// Markdown renderer
// ------------------------------

function renderMarkdown(markdown) {
    const lines = escapeHTML(markdown).split("\n");
    const output = [];

    let list = null;
    let code = false;
    let codeLines = [];

    const inline = (text) => text
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
        .replace(
            /(^|[^*])\*([^*]+)\*(?!\*)/g,
            "$1<em>$2</em>"
        );

    function closeList() {
        if (list) {
            output.push(`</${list}>`);
            list = null;
        }
    }

    for (const line of lines) {
        if (/^\s*```/.test(line)) {
            closeList();

            if (!code) {
                code = true;
                codeLines = [];
            } else {
                output.push(
                    `<pre><code>${codeLines.join("\n")}</code></pre>`
                );
                code = false;
            }

            continue;
        }

        if (code) {
            codeLines.push(line);
            continue;
        }

        const heading = line.match(/^(#{1,3})\s+(.+)$/);

        if (heading) {
            closeList();

            const level = heading[1].length;

            output.push(
                `<h${level}>${inline(heading[2])}</h${level}>`
            );

            continue;
        }

        const item = line.match(/^\s*[-*]\s+(.+)$/);
        const numbered = line.match(/^\s*\d+\.\s+(.+)$/);

        if (item || numbered) {
            const type = item ? "ul" : "ol";

            if (list !== type) {
                closeList();
                list = type;
                output.push(`<${type}>`);
            }

            output.push(
                `<li>${inline((item || numbered)[1])}</li>`
            );

            continue;
        }

        closeList();

        if (line.trim()) {
            output.push(`<p>${inline(line)}</p>`);
        }
    }

    closeList();

    if (code) {
        output.push(
            `<pre><code>${codeLines.join("\n")}</code></pre>`
        );
    }

    return output.join("");
}

// ------------------------------
// Chat messages
// ------------------------------

function addUserMessage(question) {
    const element = document.createElement("div");

    element.className = "message user-message";
    element.textContent = question;

    messages.appendChild(element);
}

function addAssistantMessage(text, isError = false) {
    const wrapper = document.createElement("div");
    wrapper.className = "message assistant-message";

    const avatar = document.createElement("div");
    avatar.className = "assistant-avatar";
    avatar.textContent = "C";

    const body = document.createElement("div");
    body.className = "answer-body";

    if (isError) {
        body.classList.add("message-error");
        body.textContent = text;
    } else {
        body.innerHTML = renderMarkdown(text);
    }

    wrapper.append(avatar, body);
    messages.appendChild(wrapper);

    return body;
}

function scrollToLatest() {
    chatScroll.scrollTo({
        top: chatScroll.scrollHeight,
        behavior: "smooth",
    });
}

// ------------------------------
// Ask question - FastAPI backend
// ------------------------------

async function askQuestion(question) {
    if (busy || !question.trim()) return;

    busy = true;

    welcome.hidden = true;
    sendButton.disabled = true;
    sendButton.textContent = "…";

    addUserMessage(question);

    const answerBody = addAssistantMessage(
        "Searching your conversations..."
    );

    answerBody.classList.add("loading-dots");

    scrollToLatest();

    try {
        const response = await fetch("/ask", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({ question }),
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "Answer generation failed."
            );
        }

        answerBody.classList.remove("loading-dots");
        answerBody.innerHTML = renderMarkdown(data.answer);

    } catch (error) {
        answerBody.classList.remove("loading-dots");
        answerBody.classList.add("message-error");

        answerBody.textContent =
            error.message || "Could not connect to the backend.";

    } finally {
        busy = false;
        sendButton.disabled = false;
        sendButton.textContent = "↑";

        scrollToLatest();
    }
}

// ------------------------------
// Chat form events
// ------------------------------

form.addEventListener("submit", async (event) => {
    event.preventDefault();

    const question = input.value.trim();

    if (!question || busy) return;

    input.value = "";
    input.style.height = "auto";

    await askQuestion(question);
});

input.addEventListener("input", () => {
    input.style.height = "auto";

    input.style.height =
        `${Math.min(input.scrollHeight, 150)}px`;
});

input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        form.requestSubmit();
    }
});

// ------------------------------
// Suggested questions
// ------------------------------

document.querySelectorAll("[data-question]").forEach((button) => {
    button.addEventListener("click", () => {
        showWorkspace("chat");

        input.value = button.dataset.question;
        input.focus();
    });
});

// ------------------------------
// New chat
// ------------------------------

$("new-chat").addEventListener("click", () => {
    if (busy) {
        showToast(
            "Wait for the current answer to finish first."
        );
        return;
    }

    messages.replaceChildren();

    welcome.hidden = false;

    input.value = "";
    input.style.height = "auto";

    showWorkspace("chat");
    input.focus();
});

// ------------------------------
// Knowledge source loading
// ------------------------------

async function loadSource() {
    sourceFilename.textContent = "Loading...";
    sourceMetadata.textContent = "Fetching source details...";

    try {
        const response = await fetch("/api/source");
        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "Could not load the source."
            );
        }

        sourceText = data.content;

        sourceFilename.textContent = data.filename;

        sourceMetadata.textContent =
            `${formatBytes(data.size_bytes)} · Plain text`;

        sourceContent.textContent = data.content;

        sourceLoaded = true;

    } catch (error) {
        sourceFilename.textContent = "Source unavailable";
        sourceMetadata.textContent = error.message;
        sourceContent.textContent = error.message;
    }
}

function formatBytes(bytes) {
    if (bytes < 1024) {
        return `${bytes} bytes`;
    }

    if (bytes < 1024 * 1024) {
        return `${(bytes / 1024).toFixed(1)} KB`;
    }

    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

// ------------------------------
// View / hide source contents
// ------------------------------

toggleSource.addEventListener("click", () => {
    const opening = sourceContentCard.hidden;

    sourceContentCard.hidden = !opening;

    toggleSource.setAttribute(
        "aria-expanded",
        String(opening)
    );

    toggleSource.innerHTML = opening
        ? "Hide contents <span>⌃</span>"
        : "View contents <span>⌄</span>";
});

// ------------------------------
// Copy source contents
// ------------------------------

$("copy-source").addEventListener("click", async () => {
    if (!sourceLoaded) {
        showToast("The source file has not loaded yet.");
        return;
    }

    try {
        await navigator.clipboard.writeText(sourceText);

        showToast("Conversation text copied.");

    } catch {
        showToast("Clipboard access is unavailable.");
    }
});

// ------------------------------
// Upload placeholder
// ------------------------------

$("upload-button").addEventListener("click", () => {
    showToast("TXT upload support is coming soon.");
});

// ------------------------------
// Workspace navigation
// ------------------------------

function showWorkspace(workspace) {
    const isChat = workspace === "chat";
    const isSource = workspace === "source";
    const isAbout = workspace === "about";

    // Display only the selected center workspace.
    chatView.hidden = !isChat;
    sourceView.hidden = !isSource;
    aboutView.hidden = !isAbout;

    // Update active navigation styles.
    chatNav.classList.toggle("active", isChat);
    sourceNav.classList.toggle("active", isSource);
    aboutNav.classList.toggle("active", isAbout);

    // Update navigation accessibility state.
    if (isChat) {
        chatNav.setAttribute("aria-current", "page");
    } else {
        chatNav.removeAttribute("aria-current");
    }

    if (isSource) {
        sourceNav.setAttribute("aria-current", "page");
    } else {
        sourceNav.removeAttribute("aria-current");
    }

    if (isAbout) {
        aboutNav.setAttribute("aria-current", "page");
    } else {
        aboutNav.removeAttribute("aria-current");
    }

    // Update the header for each page.
    if (isChat) {
        pageEyebrow.textContent =
            "CONVERSATION INTELLIGENCE";

        pageTitle.textContent =
            "Ask your conversations";

    } else if (isSource) {
        pageEyebrow.textContent = "YOUR DATA";

        pageTitle.textContent =
            "Knowledge source";

    } else if (isAbout) {
        pageEyebrow.textContent =
            "CONVERSATION INTELLIGENCE";

        pageTitle.textContent =
            "About ConvoStruct";
    }

    // Focus the question input when returning to chat.
    if (isChat) {
        input.focus({ preventScroll: true });
    }
}

// Navigation button listeners.
chatNav.addEventListener("click", () => {
    showWorkspace("chat");
});

sourceNav.addEventListener("click", () => {
    showWorkspace("source");
});

aboutNav.addEventListener("click", () => {
    showWorkspace("about");
});

// ------------------------------
// Initialize application
// ------------------------------

showWorkspace("chat");
loadSource();
