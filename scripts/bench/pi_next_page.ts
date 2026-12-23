// Fixed, synthetic input for pi_tool_loop.py. No filesystem access or subprocesses.
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

export default function (pi: ExtensionAPI) {
    const codes = ["maple", "river", "stone"];
    let page = 0;
    pi.registerTool({
        name: "next_page",
        label: "Read next page",
        description: "Get the next page of the fixed test report. There are exactly three pages. Call with no arguments.",
        parameters: Type.Object({}),
        async execute() {
            if (++page > codes.length) throw new Error("No more pages");
            const rows = Array.from({ length: 24 }, (_, i) => "test/unit_" + (page * 100 + i) + ".cc ... fixture enabled");
            const next = page === codes.length ? "End of report. Answer with the three codes." : "Call next_page again.";
            const text = ["Page " + page + " of 3", ...rows, "Code: " + codes[page - 1], next].join("\n");
            return { content: [{ type: "text", text }], details: { page } };
        }
    });
}
