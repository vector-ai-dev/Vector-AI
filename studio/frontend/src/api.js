
const API_BASE = "";

export async function executeWorkflow(workflow) {
    const response = await fetch(
        `${API_BASE}/api/workflow/execute`,
        {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(workflow)
        }
    );

    const data = await response.json();

    if (!response.ok) {
        throw new Error(data.detail || "Workflow execution failed.");
    }

    return data;
}

export async function getProject() {
    const response = await fetch(`${API_BASE}/api/project`);

    if (!response.ok) {
        throw new Error("Could not inspect project.");
    }

    return response.json();
}
