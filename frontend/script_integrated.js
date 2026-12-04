const API_BASE_URL = "http://127.0.0.1:8001";

const state = {
    documents: [],
    history: [],
    busy: false
};

const elements = {
    patientId: document.getElementById("patientId"),
    fileInput: document.getElementById("fileInput"),
    documents: document.getElementById("documents"),
    documentCount: document.getElementById("documentCount"),
    emptyDocuments: document.getElementById("emptyDocuments"),
    uploadStatus: document.getElementById("uploadStatus"),
    apiStatus: document.getElementById("apiStatus"),
    chatMessages: document.getElementById("chatMessages"),
    welcomeMessage: document.getElementById("welcomeMessage"),
    question: document.getElementById("question"),
    questionForm: document.getElementById("questionForm"),
    sendBtn: document.getElementById("sendBtn"),
    newChatBtn: document.getElementById("newChatBtn"),
    themeBtn: document.getElementById("themeBtn")
};

function getPatientId() {
    return elements.patientId.value.trim();
}

function validPatientId(value) {
    return /^[A-Za-z0-9_-]{1,64}$/.test(value);
}

function escapeHTML(value) {
    return String(value ?? "").replace(/[&<>"']/g, char => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#039;"
    })[char]);
}

function setUploadStatus(message, isError = false) {
    elements.uploadStatus.textContent = message;
    elements.uploadStatus.style.color = isError ? "#d84b4b" : "#218d72";
}

async function checkAPI() {
    try {
        const response = await fetch(`${API_BASE_URL}/health`);
        if (!response.ok) throw new Error("API unavailable");

        const data = await response.json();

        elements.apiStatus.innerHTML =
            `<i></i> API Connected · ${escapeHTML(data.status)}`;
    } catch (error) {
        elements.apiStatus.textContent = "API Disconnected";
        elements.apiStatus.style.color = "#d84b4b";
    }
}

function renderDocuments() {
    elements.documents.innerHTML = "";

    if (state.documents.length === 0) {
        elements.documents.innerHTML =
            '<p style="padding:12px;color:#8d95ad;font-size:12px;">No documents uploaded yet.</p>';
    }

    state.documents.forEach(doc => {
        const item = document.createElement("div");
        item.className = "document-item";

        const checkbox = document.createElement("input");
        checkbox.type = "checkbox";
        checkbox.checked = doc.selected;
        checkbox.setAttribute("aria-label", `Select ${doc.filename}`);

        checkbox.addEventListener("change", () => {
            doc.selected = checkbox.checked;
            updateDocumentCount();
        });

        const icon = document.createElement("div");
        icon.className = "file-icon";
        icon.textContent = doc.filename.split(".").pop().toUpperCase();

        const name = document.createElement("div");
        name.className = "document-name";

        const title = document.createElement("b");
        title.textContent = doc.filename;

        const details = document.createElement("span");
        details.textContent =
            `${doc.pages} pages · ${doc.chunks} chunks`;

        name.append(title, details);

        const remove = document.createElement("button");
        remove.className = "doc-remove";
        remove.type = "button";
        remove.textContent = "×";
        remove.title = "Remove from current selection";

        remove.addEventListener("click", () => {
            state.documents = state.documents.filter(
                entry => entry.document_id !== doc.document_id
            );
            renderDocuments();
        });

        item.append(checkbox, icon, name, remove);
        elements.documents.appendChild(item);
    });

    updateDocumentCount();
}

function updateDocumentCount() {
    const selected = state.documents.filter(doc => doc.selected).length;
    elements.documentCount.textContent = `${selected} selected`;
}

async function uploadFiles(files) {
    if (state.busy) return;

    const patientId = getPatientId();

    if (!validPatientId(patientId)) {
        setUploadStatus(
            "Enter a valid patient ID using letters, numbers, underscore or hyphen.",
            true
        );
        return;
    }

    if (!files.length) return;

    const allowed = /\.(pdf|png|jpe?g|webp)$/i;

    for (const file of files) {
        if (!allowed.test(file.name)) {
            setUploadStatus(`Unsupported file: ${file.name}`, true);
            return;
        }

        if (file.size > 15 * 1024 * 1024) {
            setUploadStatus(`${file.name} exceeds the 15 MB limit.`, true);
            return;
        }
    }

    state.busy = true;
    elements.sendBtn.disabled = true;
    setUploadStatus("Uploading and processing documents...");

    const formData = new FormData();
    formData.append("patient_id", patientId);

    for (const file of files) {
        formData.append("files", file);
    }

    const controller = new AbortController();
    const timerId = setTimeout(() => controller.abort(), 300000);

    try {
        const response = await fetch(`${API_BASE_URL}/upload-pdf`, {
            method: "POST",
            body: formData,
            signal: controller.signal
        });

        let data = {};
        try {
            data = await response.json();
        } catch (_jsonErr) {
            data = {};
        }

        if (!response.ok) {
            const msg = typeof data.detail === "object" ? data.detail?.message : data.detail;
            throw new Error(msg || `Upload request failed (HTTP ${response.status}).`);
        }

        let successCount = 0;
        let failedCount = 0;

        for (const result of data.results || []) {
            if (result.status === "success") {
                successCount++;

                if (!state.documents.some(
                    doc => doc.document_id === result.document_id
                )) {
                    state.documents.push({
                        filename: result.filename,
                        storage_filename: result.storage_filename || null,
                        document_id: result.document_id,
                        patient_id: result.patient_id,
                        pages: result.pages,
                        chunks: result.chunks,
                        selected: true
                    });
                }
            } else {
                failedCount++;
                addSystemMessage(
                    `Upload failed for ${result.filename}: ${result.error || "Unknown error"}`
                );
            }
        }

        renderDocuments();

        setUploadStatus(
            `Upload completed: ${successCount} successful, ${failedCount} failed.`,
            failedCount > 0 && successCount === 0
        );

    } catch (error) {
        const msg = error.name === "AbortError"
            ? "Upload timed out while waiting for indexing."
            : error.message;
        setUploadStatus(msg, true);
    } finally {
        clearTimeout(timerId);
        state.busy = false;
        elements.sendBtn.disabled = false;
        elements.fileInput.value = "";
    }
}

function addUserMessage(message) {
    elements.welcomeMessage?.remove();

    const row = document.createElement("div");
    row.className = "message-row user";

    const bubble = document.createElement("div");
    bubble.className = "user-bubble";
    bubble.textContent = message;

    row.appendChild(bubble);
    elements.chatMessages.appendChild(row);
    row.scrollIntoView({ behavior: "smooth", block: "end" });
}

function addSystemMessage(message) {
    elements.welcomeMessage?.remove();

    const row = document.createElement("div");
    row.className = "ai-row";

    const card = document.createElement("div");
    card.className = "ai-card";

    const paragraph = document.createElement("p");
    paragraph.textContent = message;

    card.appendChild(paragraph);
    row.appendChild(card);
    elements.chatMessages.appendChild(row);
}

function addAssistantMessage(data) {
    const row = document.createElement("div");
    row.className = "ai-row";

    const avatar = document.createElement("div");
    avatar.className = "ai-avatar";
    avatar.textContent = "✦";

    const card = document.createElement("div");
    card.className = "ai-card";

    const answer = document.createElement("p");
    answer.textContent = data.answer || "No answer was returned.";

    card.appendChild(answer);

    const metadata = document.createElement("p");
    metadata.style.cssText =
        "margin-top:10px;font-size:11px;color:#8992aa;";

    if (data.abstained) {
        const reason = data.reason ? ` (${data.reason})` : "";
        metadata.textContent = `MODE C · No supported answer generated${reason}`;
    } else {
        let modeLabel = "MODE A · AI-generated answer";
        if (data.demo_fallback || data.answer_mode === "extracted_evidence") {
            modeLabel = "MODE B · Evidence-only fallback (AI unavailable)";
        } else if (data.answer_mode === "local_llm") {
            modeLabel = `MODE A · Local LLM (${data.provider || "local"})`;
        }
        metadata.textContent =
            `${modeLabel} · ` +
            `Language: ${data.language || "Not specified"} · ` +
            `Citation validation: ${data.citations_valid ? "Valid page reference found" : "No validated page citation returned"}`;
    }

    card.appendChild(metadata);

    if (Array.isArray(data.sources) && data.sources.length) {
        const sources = document.createElement("div");
        sources.className = "sources";

        const label = document.createElement("span");
        label.className = "sources-label";
        label.textContent = "Sources:";

        sources.appendChild(label);

        data.sources.forEach(source => {
            const button = document.createElement("button");
            button.className = "source-btn";
            button.type = "button";
            button.textContent =
                `${source.filename || "Document"} · Page ${source.page}`;

            button.addEventListener("click", () => {
                addSystemMessage(
                    `Source: ${source.filename || "Document"}\n` +
                    `Document ID: ${source.document_id || "Unknown"}\n` +
                    `Page: ${source.page}\n` +
                    `Relevance score: ${source.score ?? "Not available"}\n\n` +
                    `${source.text || "No source text returned."}`
                );
            });

            sources.appendChild(button);
        });

        card.appendChild(sources);
    }

    row.append(avatar, card);
    elements.chatMessages.appendChild(row);
    row.scrollIntoView({ behavior: "smooth", block: "end" });
}

async function askQuestion(question) {
    if (state.busy) return;

    const patientId = getPatientId();

    if (!validPatientId(patientId)) {
        addSystemMessage("Please enter a valid patient ID before asking a question.");
        return;
    }

    const selectedDocuments = state.documents.filter(
        doc => doc.selected && doc.patient_id === patientId
    );

    if (!selectedDocuments.length) {
        addSystemMessage(
            "Upload at least one document for this patient and select it before asking a question."
        );
        return;
    }

    state.busy = true;
    elements.sendBtn.disabled = true;

    addUserMessage(question);

    const loading = document.createElement("div");
    loading.className = "ai-row";
    loading.id = "answerLoading";
    loading.innerHTML =
        '<div class="ai-avatar">✦</div><div class="ai-card"><p>Searching your selected documents...</p></div>';

    elements.chatMessages.appendChild(loading);

    const controller = new AbortController();
    const timerId = setTimeout(() => controller.abort(), 120000);

    try {
        const response = await fetch(`${API_BASE_URL}/ask`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            signal: controller.signal,
            body: JSON.stringify({
                question,
                patient_id: patientId,
                document_ids: selectedDocuments.map(doc => doc.document_id),
                history: state.history.slice(-6)
            })
        });

        let data = {};
        try {
            data = await response.json();
        } catch (_jsonErr) {
            data = {};
        }

        if (!response.ok) {
            const detailObj = typeof data.detail === "object" ? data.detail : null;
            const msg = detailObj?.message || (typeof data.detail === "string" ? data.detail : null);
            const prefix = detailObj?.mode_code === "MODE_D" ? "[Retrieval/Backend Error] " : "";
            throw new Error(`${prefix}${msg || `Question request failed (HTTP ${response.status}).`}`);
        }

        addAssistantMessage(data);
        state.history.push({ role: "user", content: question });
        if (data.answer) {
            state.history.push({ role: "assistant", content: String(data.answer).slice(0, 500) });
        }
        if (state.history.length > 8) {
            state.history = state.history.slice(-8);
        }

    } catch (error) {
        const msg = error.name === "AbortError"
            ? "Request timed out while waiting for an answer."
            : error.message;
        addSystemMessage(`Unable to get an answer: ${msg}`);
    } finally {
        clearTimeout(timerId);
        loading.remove();
        state.busy = false;
        elements.sendBtn.disabled = false;
    }
}

elements.fileInput.addEventListener("change", event => {
    uploadFiles(Array.from(event.target.files || []));
});

elements.questionForm.addEventListener("submit", event => {
    event.preventDefault();

    const question = elements.question.value.trim();
    if (!question) return;

    elements.question.value = "";
    askQuestion(question);
});

document.querySelectorAll(".suggestion").forEach(button => {
    button.addEventListener("click", () => {
        elements.question.value = button.dataset.question || "";
        elements.question.focus();
    });
});

elements.newChatBtn.addEventListener("click", () => {
    state.history = [];
    elements.chatMessages.innerHTML = `
        <div class="welcome" id="welcomeMessage">
            <img src="logo.png" alt="">
            <h2>Welcome to MED-RAG</h2>
            <p>Ask a new question about your selected medical documents.</p>
        </div>
    `;
    elements.question.value = "";
});

elements.themeBtn.addEventListener("click", () => {
    document.body.classList.toggle("dark");
});

elements.patientId.addEventListener("change", () => {
    const patientId = getPatientId();

    if (state.documents.some(doc => doc.patient_id !== patientId)) {
        state.documents = [];
        state.history = [];
        renderDocuments();
        setUploadStatus(
            "Patient ID changed. Upload the documents for this patient workspace again."
        );
    }
});

checkAPI();
renderDocuments();
