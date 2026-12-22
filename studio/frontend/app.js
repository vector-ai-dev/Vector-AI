import { executeWorkflow } from "./src/api.js";

const canvas = document.querySelector("#canvas");
const canvasWorld = document.querySelector("#canvas-world");
const runButton = document.querySelector("#run-workflow");
const executionLogs = document.querySelector("#execution-logs");
const chatPanel = document.querySelector("#chat-panel");
const propertyContent = document.querySelector("#property-content");
const svg = document.querySelector("#connections");

let selectedId = null;
let zoom = 1;
let panX = 0;
let panY = 0;
let panState = null;
let spacePressed = false;
let dragState = null;
let pendingConnection = null;

const STORAGE_KEY = "vector-studio-workflow-v2";

const workflow = {
    id: "vector-studio-workflow",
    task: "Inspect my project",
    nodes: [
        { id: "start", type: "trigger", config: {}, x: 90, y: 180 },
        {
            id: "agent",
            type: "agent",
            config: { action: "inspect_project" },
            x: 390,
            y: 180
        },
        { id: "end", type: "output", config: {}, x: 720, y: 180 }
    ],
    edges: [["start", "agent"], ["agent", "end"]]
};

const definitions = {
    trigger: {
        label: "Trigger",
        title: "Start",
        description: "Workflow entry point",
        icon: "▶",
        className: "start-node"
    },
    agent: {
        label: "AI AGENT",
        title: "VECTOR Agent",
        description: "Understand and execute tasks",
        icon: "✳",
        className: "agent-node"
    },
    output: {
        label: "OUTPUT",
        title: "Result",
        description: "Workflow output",
        icon: "✓",
        className: "end-node"
    }
};

function makeId() {
    return `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 7)}`;
}

function addLog(message, type = "info") {
    const line = document.createElement("div");
    line.className = `log-entry log-${type}`;
    line.textContent = `[${new Date().toLocaleTimeString()}] ${message}`;
    executionLogs.appendChild(line);
    executionLogs.scrollTop = executionLogs.scrollHeight;
}

function clearLogs() {
    executionLogs.replaceChildren();
}

function showLogs() {
    chatPanel.hidden = true;
    executionLogs.hidden = false;

    document.querySelectorAll(".tab").forEach(tab => {
        tab.classList.toggle("active", tab.dataset.tab === "logs");
    });
}

function getNode(id) {
    return workflow.nodes.find(node => node.id === id);
}

function getNodeElement(id) {
    return [...canvas.querySelectorAll(".node")]
        .find(element => element.dataset.node === id);
}

function createNodeElement(node) {
    const definition = definitions[node.type];
    const element = document.createElement("div");

    element.className = `node ${definition.className}`;
    element.dataset.node = node.id;

    element.addEventListener("contextmenu", event => {
        event.preventDefault();
        event.stopPropagation();
        selectNode(node.id);
    });
    element.style.left = `${node.x}px`;
    element.style.top = `${node.y}px`;

    const heading = document.createElement("div");
    heading.className = "node-heading";

    const icon = document.createElement("span");
    icon.className = "node-icon";
    icon.textContent = definition.icon;

    const label = document.createElement("span");
    label.textContent = definition.label;

    heading.append(icon, label);

    const title = document.createElement("h3");
    title.textContent = node.config.title || definition.title;

    const description = document.createElement("p");
    description.textContent = node.config.description || definition.description;

    element.append(heading, title, description);

    if (node.type === "agent") {
        const tools = document.createElement("div");
        tools.className = "node-tools";

        ["⌕ Search files", "▤ Read & edit", "⌘ Run tests"].forEach(text => {
            const item = document.createElement("span");
            item.textContent = text;
            tools.appendChild(item);
        });

        element.appendChild(tools);
    }

    if (node.type !== "trigger") {
        const input = document.createElement("button");
        input.type = "button";
        input.className = "node-port input";
        input.title = "Connect from another node";
        input.addEventListener("click", event => {
            event.stopPropagation();
            completeConnection(node.id);
        });
        element.appendChild(input);
    }

    if (node.type !== "output") {
        const output = document.createElement("button");
        output.type = "button";
        output.className = "node-port output";
        output.title = "Connect to another node";
        output.addEventListener("click", event => {
            event.stopPropagation();
            beginConnection(node.id);
        });
        element.appendChild(output);
    }

    element.addEventListener("click", event => {
        if (event.target.closest(".node-port")) return;
        selectNode(node.id);
    });

    element.addEventListener("pointerdown", event => {
        if (event.button !== 0 || spacePressed) return;
        if (event.target.closest("button")) return;

        dragState = {
            id: node.id,
            startX: event.clientX,
            startY: event.clientY,
            originalX: node.x,
            originalY: node.y
        };

        element.setPointerCapture(event.pointerId);
        selectNode(node.id);
    });

    element.addEventListener("pointermove", event => {
        if (!dragState || dragState.id !== node.id) return;

        node.x = Math.max(0, dragState.originalX +
            (event.clientX - dragState.startX) / zoom);

        node.y = Math.max(0, dragState.originalY +
            (event.clientY - dragState.startY) / zoom);

        element.style.left = `${node.x}px`;
        element.style.top = `${node.y}px`;
        drawConnections();
    });

    element.addEventListener("pointerup", () => {
        dragState = null;
    });

    element.addEventListener("pointercancel", () => {
        dragState = null;
    });

    return element;
}

function renderNodes() {
    canvas.querySelectorAll(".node").forEach(node => node.remove());

    workflow.nodes.forEach(node => {
        canvasWorld.insertBefore(createNodeElement(node), svg);
    });

    if (selectedId && getNode(selectedId)) {
        getNodeElement(selectedId)?.classList.add("selected");
    }

    drawConnections();
}

function drawConnections() {
    if (!svg) return;

    svg.replaceChildren();

    const canvasRect = canvas.getBoundingClientRect();

    for (const [sourceId, targetId] of workflow.edges) {
        const source = getNodeElement(sourceId);
        const target = getNodeElement(targetId);

        if (!source || !target) continue;

        const a = source.getBoundingClientRect();
        const b = target.getBoundingClientRect();

        const x1 = (a.right - canvasRect.left - panX) / zoom;
        const y1 = (a.top + a.height / 2 - canvasRect.top - panY) / zoom;
        const x2 = (b.left - canvasRect.left - panX) / zoom;
        const y2 = (b.top + b.height / 2 - canvasRect.top - panY) / zoom;

        const curve = Math.max(50, Math.abs(x2 - x1) / 2);

        const path = document.createElementNS(
            "http://www.w3.org/2000/svg", "path"
        );

        path.setAttribute(
            "d",
            `M ${x1} ${y1} C ${x1 + curve} ${y1}, ${x2 - curve} ${y2}, ${x2} ${y2}`
        );

        path.setAttribute("fill", "none");
        path.setAttribute("stroke", "#78877f");
        path.setAttribute("stroke-width", "2");

        svg.appendChild(path);
    }
}

function selectNode(id) {
    selectedId = id;
    document.querySelector("#properties-panel")?.classList.add("open");

    canvas.querySelectorAll(".node").forEach(element => {
        element.classList.toggle("selected", element.dataset.node === id);
    });

    renderProperties();
}

function renderProperties() {
    propertyContent.replaceChildren();

    const node = getNode(selectedId);

    if (!node) {
        const empty = document.createElement("div");
        empty.className = "empty-properties";
        empty.textContent = "No node selected";
        propertyContent.appendChild(empty);
        return;
    }

    const heading = document.createElement("h4");
    heading.textContent = definitions[node.type].title;
    propertyContent.appendChild(heading);

    const idText = document.createElement("p");
    idText.textContent = `ID: ${node.id}`;
    propertyContent.appendChild(idText);

    function addField(labelText, value, callback, type = "text") {
        const label = document.createElement("label");
        label.textContent = labelText;

        const input = document.createElement("input");
        input.type = type;
        input.value = value || "";
        input.addEventListener("change", () => {
            callback(input.value);
            markUnsaved();
            renderNodes();
            selectNode(node.id);
        });

        label.appendChild(input);
        propertyContent.appendChild(label);
    }

    addField("Node title", node.config.title || definitions[node.type].title,
        value => { node.config.title = value; });

    addField("Description", node.config.description || definitions[node.type].description,
        value => { node.config.description = value; });

    if (node.type === "agent") {
        const label = document.createElement("label");
        label.textContent = "Agent action";

        const select = document.createElement("select");

        [
            ["inspect_project", "Inspect project"],
            ["search", "Search files"]
        ].forEach(([value, text]) => {
            const option = document.createElement("option");
            option.value = value;
            option.textContent = text;
            select.appendChild(option);
        });

        select.value = node.config.action || "inspect_project";

        select.addEventListener("change", () => {
            node.config.action = select.value;
            markUnsaved();
            renderNodes();
            selectNode(node.id);
        });

        label.appendChild(select);
        propertyContent.appendChild(label);

        if (node.config.action === "search") {
            addField("Search query", node.config.query || "",
                value => { node.config.query = value; });
        }
    }

    if (node.type !== "trigger") {
        const remove = document.createElement("button");
        remove.type = "button";
        remove.textContent = "Delete node";
        remove.className = "delete-node-button";
        remove.addEventListener("click", () => deleteNode(node.id));
        propertyContent.appendChild(remove);
    }
}

function markUnsaved() {
    const status = document.querySelector(".save-status");
    if (status) status.textContent = "Unsaved changes";
}

function addNode(type) {
    if (!definitions[type]) return;

    const node = {
        id: `${type}-${makeId()}`,
        type,
        config: {
            ...(type === "agent" ? { action: "inspect_project" } : {})
        },
        x: 120 + (workflow.nodes.length % 3) * 250,
        y: 100 + Math.floor(workflow.nodes.length / 3) * 180
    };

    workflow.nodes.push(node);
    renderNodes();
    selectNode(node.id);
    markUnsaved();
    addLog(`Added ${type} node.`);
}

function deleteNode(id) {
    const node = getNode(id);
    if (!node || node.type === "trigger") return;

    workflow.nodes = workflow.nodes.filter(item => item.id !== id);
    workflow.edges = workflow.edges.filter(
        ([source, target]) => source !== id && target !== id
    );

    selectedId = null;
    document.querySelector("#properties-panel")?.classList.remove("open");
    renderNodes();
    renderProperties();
    markUnsaved();
    addLog(`Deleted node ${id}.`);
}

function beginConnection(id) {
    pendingConnection = id;
    addLog(`Select an input port to connect from ${id}.`);
}

function completeConnection(targetId) {
    if (!pendingConnection) {
        addLog("Choose an output port first.", "error");
        return;
    }

    const sourceId = pendingConnection;
    pendingConnection = null;

    if (sourceId === targetId) {
        addLog("A node cannot connect to itself.", "error");
        return;
    }

    const source = getNode(sourceId);
    const target = getNode(targetId);

    if (!source || !target || source.type === "output" ||
        target.type === "trigger") {
        addLog("Invalid connection.", "error");
        return;
    }

    if (workflow.edges.some(([a, b]) => a === sourceId && b === targetId)) {
        addLog("Connection already exists.", "error");
        return;
    }

    if (workflow.edges.some(([a]) => a === sourceId)) {
        addLog("This workflow engine currently supports one outgoing connection per node.", "error");
        return;
    }

    workflow.edges.push([sourceId, targetId]);
    renderNodes();
    markUnsaved();
    addLog(`Connected ${sourceId} → ${targetId}.`, "success");
}

function validateLocally() {
    const triggers = workflow.nodes.filter(node => node.type === "trigger");
    const outputs = workflow.nodes.filter(node => node.type === "output");

    if (triggers.length !== 1) {
        throw new Error("A workflow must have exactly one trigger.");
    }

    if (outputs.length === 0) {
        throw new Error("Add an Output node before running.");
    }

    const reachable = new Set();
    let current = triggers[0].id;

    while (current && !reachable.has(current)) {
        reachable.add(current);
        const edge = workflow.edges.find(([source]) => source === current);
        current = edge?.[1];
    }

    if (reachable.size !== workflow.nodes.length) {
        throw new Error("Every node must be connected in one workflow path.");
    }

    if (!outputs.some(node => reachable.has(node.id))) {
        throw new Error("Connect the workflow to an Output node.");
    }
}

async function runWorkflow() {
    if (runButton.disabled) return;

    try {
        validateLocally();
    } catch (error) {
        clearLogs();
        showLogs();
        addLog(error.message, "error");
        return;
    }

    runButton.disabled = true;
    runButton.textContent = "⏳ Running...";
    clearLogs();
    showLogs();

    try {
        addLog("Connecting to VECTOR backend...");

        const payload = {
            id: workflow.id,
            task: workflow.task,
            nodes: workflow.nodes.map(({ id, type, config }) => ({
                id, type, config
            })),
            edges: workflow.edges
        };

        const result = await executeWorkflow(payload);

        addLog("Backend connection successful.", "success");

        for (const event of result.events || []) {
            addLog(
                `${event.event} — ${event.node_id || "VECTOR"}`,
                event.event === "workflow_completed" ? "success" : "info"
            );
        }

        if (result.status === "completed") {
            addLog("Workflow completed successfully.", "success");

            if (result.result?.data?.file_count !== undefined) {
                addLog(`Files found: ${result.result.data.file_count}`, "success");
            }
        } else {
            addLog("Unexpected workflow status.", "error");
        }
    } catch (error) {
        addLog(`Execution failed: ${error.message}`, "error");
    } finally {
        runButton.disabled = false;
        runButton.textContent = "▶ Run workflow";
    }
}

runButton?.addEventListener("click", runWorkflow);


document.querySelector("#close-properties")?.addEventListener("click", () => {
    document.querySelector("#properties-panel")?.classList.remove("open");
});

const nodeLibrary = document.querySelector("#node-library");

function openNodeLibrary() {
    if (!nodeLibrary) return;
    nodeLibrary.hidden = false;
    nodeLibrary.setAttribute("aria-hidden", "false");
}

function closeNodeLibrary() {
    if (!nodeLibrary) return;
    nodeLibrary.hidden = true;
    nodeLibrary.setAttribute("aria-hidden", "true");
}

document.querySelector("#add-node")?.addEventListener("click", openNodeLibrary);
document.querySelector("#close-node-library")?.addEventListener("click", closeNodeLibrary);

nodeLibrary?.querySelectorAll("[data-create-node]").forEach(item => {
    item.addEventListener("click", () => {
        const type = item.dataset.createNode;

        if (type === "trigger" &&
            workflow.nodes.some(node => node.type === "trigger")) {
            addLog("A workflow can only have one Trigger node.", "error");
            closeNodeLibrary();
            return;
        }

        addNode(type);
        closeNodeLibrary();
    });
});

nodeLibrary?.addEventListener("click", event => {
    if (event.target === nodeLibrary) closeNodeLibrary();
});

document.querySelectorAll(".tab").forEach(tab => {
    tab.addEventListener("click", () => {
        const logs = tab.dataset.tab === "logs";
        chatPanel.hidden = logs;
        executionLogs.hidden = !logs;

        document.querySelectorAll(".tab").forEach(item => {
            item.classList.toggle("active", item === tab);
        });
    });
});

document.querySelector("#zoom-in")?.addEventListener("click", () => {
    zoom = Math.min(1.8, zoom + 0.1);
    updateZoom();
});

document.querySelector("#zoom-out")?.addEventListener("click", () => {
    zoom = Math.max(0.5, zoom - 0.1);
    updateZoom();
});

function updateZoom() {
    if (canvasWorld) {
        canvasWorld.style.transform =
            `translate(${panX}px, ${panY}px) scale(${zoom})`;
    }

    const label = document.querySelector("#zoom-level");
    if (label) label.textContent = `${Math.round(zoom * 100)}%`;

    drawConnections();
}


// VECTOR CANVAS NAVIGATION
canvas.addEventListener("contextmenu", event => {
    event.preventDefault();
});

canvas.addEventListener("pointerdown", event => {
    const panRequested =
        event.button === 2 ||
        event.button === 1 ||
        (event.button === 0 && spacePressed);

    if (!panRequested) return;

    event.preventDefault();
    panState = {
        pointerId: event.pointerId,
        startX: event.clientX,
        startY: event.clientY,
        originalX: panX,
        originalY: panY
    };

    canvas.setPointerCapture(event.pointerId);
    canvas.classList.add("is-panning");
});

canvas.addEventListener("pointermove", event => {
    if (!panState || event.pointerId !== panState.pointerId) return;

    panX = panState.originalX + event.clientX - panState.startX;
    panY = panState.originalY + event.clientY - panState.startY;

    updateZoom();
});

function stopCanvasPan(event) {
    if (!panState) return;
    if (event && event.pointerId !== panState.pointerId) return;

    panState = null;
    canvas.classList.remove("is-panning");
}

canvas.addEventListener("pointerup", stopCanvasPan);
canvas.addEventListener("pointercancel", stopCanvasPan);
canvas.addEventListener("lostpointercapture", stopCanvasPan);

canvas.addEventListener("wheel", event => {
    event.preventDefault();

    const rect = canvas.getBoundingClientRect();
    const mouseX = event.clientX - rect.left;
    const mouseY = event.clientY - rect.top;

    const worldX = (mouseX - panX) / zoom;
    const worldY = (mouseY - panY) / zoom;

    const nextZoom = Math.max(
        0.2,
        Math.min(2.5, zoom * Math.exp(-event.deltaY * 0.001))
    );

    zoom = nextZoom;
    panX = mouseX - worldX * zoom;
    panY = mouseY - worldY * zoom;

    updateZoom();
}, { passive: false });

document.addEventListener("keydown", event => {
    const tag = event.target?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || event.target?.isContentEditable) return;

    if (event.code === "Space" && canvas.matches(":hover")) {
        spacePressed = true;
        event.preventDefault();
    }
});

document.addEventListener("keyup", event => {
    if (event.code === "Space") spacePressed = false;
});

window.addEventListener("blur", () => {
    spacePressed = false;
    stopCanvasPan();
});

function saveWorkflow() {
    const data = {
        id: workflow.id,
        task: workflow.task,
        nodes: workflow.nodes,
        edges: workflow.edges
    };

    localStorage.setItem(STORAGE_KEY, JSON.stringify(data));

    const status = document.querySelector(".save-status");
    if (status) status.textContent = "All changes saved";

    addLog("Workflow saved locally.", "success");
}

function restoreWorkflow() {
    try {
        const saved = localStorage.getItem(STORAGE_KEY);
        if (!saved) return;

        const data = JSON.parse(saved);

        if (!Array.isArray(data.nodes) || !Array.isArray(data.edges)) return;

        workflow.id = data.id || workflow.id;
        workflow.task = data.task || workflow.task;
        workflow.nodes = data.nodes;
        workflow.edges = data.edges;
    } catch (error) {
        console.warn("Could not restore workflow:", error);
    }
}

document.querySelector("#save-button")?.addEventListener("click", saveWorkflow);

document.querySelector(".new-workflow")?.addEventListener("click", () => {
    if (!confirm("Create a new workflow? Unsaved changes will be lost.")) return;

    workflow.id = `workflow-${makeId()}`;
    workflow.task = "Inspect my project";
    workflow.nodes = [
        { id: "start", type: "trigger", config: {}, x: 90, y: 180 },
        { id: "agent", type: "agent", config: { action: "inspect_project" }, x: 390, y: 180 },
        { id: "end", type: "output", config: {}, x: 720, y: 180 }
    ];
    workflow.edges = [["start", "agent"], ["agent", "end"]];
    selectedId = null;
    document.querySelector("#properties-panel")?.classList.remove("open");
    renderNodes();
    renderProperties();
    markUnsaved();
});

restoreWorkflow();
renderNodes();
renderProperties();

window.addEventListener("resize", drawConnections);

console.log("VECTOR Studio initialized.");
