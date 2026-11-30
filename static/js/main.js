document.addEventListener("DOMContentLoaded", () => {
    // --- Live Local Precision Clock ---
    const liveClockEl = document.getElementById("live-clock");
    function updateClock() {
        const now = new Date();
        const timeStr = now.toLocaleTimeString("en-GB", { hour12: false });
        const tz = Intl.DateTimeFormat().resolvedOptions().timeZone;
        liveClockEl.textContent = `${timeStr} (${tz})`;
    }
    updateClock();
    setInterval(updateClock, 1000);

    // --- DOM Elements ---
    const sourceEditor = document.getElementById("source-text");
    const charCountEl = document.getElementById("src-char-count");
    const wordCountEl = document.getElementById("src-word-count");
    const sentCountEl = document.getElementById("src-sent-count");
    const readTimeEl = document.getElementById("src-read-time");

    const algorithmSelect = document.getElementById("algorithm-select");
    const sentenceSlider = document.getElementById("sentence-slider");
    const sliderValueDisplay = document.getElementById("slider-val-display");
    const activeModelTag = document.getElementById("active-model-tag");

    const btnGenerate = document.getElementById("btn-generate");
    const btnLoadSample = document.getElementById("btn-load-sample");
    const btnClear = document.getElementById("btn-clear");
    const btnCopy = document.getElementById("btn-copy");
    const btnDownload = document.getElementById("btn-download");

    const summaryOutput = document.getElementById("summary-output");
    const summWordsEl = document.getElementById("res-words");
    const compRatioEl = document.getElementById("res-ratio");
    const reductionEl = document.getElementById("res-reduction");

    // Edit Distance Elements
    const medSourceInput = document.getElementById("med-source");
    const medTargetInput = document.getElementById("med-target");
    const btnMedCalc = document.getElementById("btn-med-calc");
    const medResultEl = document.getElementById("med-result");

    let currentSummaryData = null;

    // --- Orbital Nodes Interactivity ---
    const orbitNodes = document.querySelectorAll(".orbit-node");
    orbitNodes.forEach(node => {
        node.addEventListener("click", () => {
            const modelTarget = node.getAttribute("data-model");
            const scrollTarget = node.getAttribute("data-scroll");

            if (modelTarget) {
                algorithmSelect.value = modelTarget;
                activeModelTag.textContent = modelTarget;

                // Toggle active orbital ring indicator
                orbitNodes.forEach(n => n.classList.remove("active-model"));
                node.classList.add("active-model");
            } else if (scrollTarget) {
                document.getElementById(scrollTarget).scrollIntoView({ behavior: "smooth" });
                // Switch to edit distance tab
                document.querySelectorAll(".tab-link").forEach(t => t.classList.remove("active"));
                document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
                document.querySelector('[data-tab="tab-distance"]').classList.add("active");
                document.getElementById("tab-distance").classList.add("active");
            }
        });
    });

    algorithmSelect.addEventListener("change", (e) => {
        activeModelTag.textContent = e.target.value;
        orbitNodes.forEach(n => {
            if (n.getAttribute("data-model") === e.target.value) {
                n.classList.add("active-model");
            } else {
                n.classList.remove("active-model");
            }
        });
    });

    // Sentence Slider Dynamic Display
    sentenceSlider.addEventListener("input", (e) => {
        sliderValueDisplay.textContent = e.target.value;
    });

    // Real-time Source Text Lexical Metrics
    function updateSourceMetrics() {
        const text = sourceEditor.value.trim();
        const charCount = text.length;
        const words = text ? text.match(/\b\w+\b/g) || [] : [];
        const wordCount = words.length;
        const sentences = text ? text.split(/[.!?]+\s+/).filter(Boolean) : [];
        const sentCount = sentences.length;
        const readTime = wordCount > 0 ? ((wordCount / 200) * 60).toFixed(1) : 0;

        charCountEl.textContent = charCount;
        wordCountEl.textContent = wordCount;
        sentCountEl.textContent = sentCount;
        readTimeEl.textContent = `${readTime}s`;
    }

    sourceEditor.addEventListener("input", updateSourceMetrics);

    // Load Sample Academic Document
    btnLoadSample.addEventListener("click", async () => {
        try {
            btnLoadSample.disabled = true;
            btnLoadSample.textContent = "Loading...";
            const res = await fetch("/api/sample");
            const data = await res.json();
            if (data.success) {
                sourceEditor.value = data.text;
                updateSourceMetrics();
                triggerLexicalAnalysis(data.text);
            }
        } catch (err) {
            alert("Error loading sample document: " + err);
        } finally {
            btnLoadSample.disabled = false;
            btnLoadSample.textContent = "📄 Load Sample Text";
        }
    });

    // Clear Workspace
    btnClear.addEventListener("click", () => {
        sourceEditor.value = "";
        updateSourceMetrics();
        summaryOutput.innerHTML = '<div class="placeholder-text">Synthesized essence will formulate here...</div>';
        summWordsEl.textContent = "-";
        compRatioEl.textContent = "-";
        reductionEl.textContent = "-";
        btnCopy.disabled = true;
        btnDownload.disabled = true;
        currentSummaryData = null;
    });

    // Synthesize Summary
    btnGenerate.addEventListener("click", async () => {
        const text = sourceEditor.value.trim();
        if (!text) {
            alert("Please input or paste a document to summarize.");
            sourceEditor.focus();
            return;
        }

        const selectedAlgorithm = algorithmSelect.value;
        const targetSentences = parseInt(sentenceSlider.value, 10);

        btnGenerate.disabled = true;
        btnGenerate.textContent = "Synthesizing...";

        try {
            const res = await fetch("/api/summarize", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    text: text,
                    method: selectedAlgorithm,
                    num_sentences: targetSentences
                })
            });

            const data = await res.json();
            if (!data.success) {
                throw new Error(data.error || "Failed to generate summary");
            }

            currentSummaryData = data;
            summaryOutput.textContent = data.summary;
            activeModelTag.textContent = data.method;

            summWordsEl.textContent = data.compression.summary_words;
            compRatioEl.textContent = `${(data.compression.compression_ratio * 100).toFixed(1)}%`;
            reductionEl.textContent = `${data.compression.reduction_percentage}%`;

            btnCopy.disabled = false;
            btnDownload.disabled = false;

            // Update workbench analytics
            triggerLexicalAnalysis(text);

        } catch (err) {
            summaryOutput.innerHTML = `<span style="color: #ef4444;">Synthesis Error: ${err.message}</span>`;
        } finally {
            btnGenerate.disabled = false;
            btnGenerate.textContent = "⚡ Synthesize Summary";
        }
    });

    // Trigger Lexical Analysis for Workbench
    async function triggerLexicalAnalysis(text) {
        if (!text.trim()) return;
        try {
            const res = await fetch("/api/analyze", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ text: text })
            });
            const data = await res.json();
            if (data.success) {
                // Unigram Table
                const unigramTbody = document.getElementById("unigram-tbody");
                unigramTbody.innerHTML = "";
                data.top_unigrams.forEach(item => {
                    const tr = document.createElement("tr");
                    tr.innerHTML = `<td><strong>${item.term}</strong></td><td>${item.frequency}</td>`;
                    unigramTbody.appendChild(tr);
                });

                // Bigrams Badges
                const bigramContainer = document.getElementById("bigrams-container");
                bigramContainer.innerHTML = "";
                data.top_bigrams.forEach(bg => {
                    const span = document.createElement("span");
                    span.className = "badge-tag";
                    span.textContent = bg;
                    bigramContainer.appendChild(span);
                });

                // Sentence Vectors
                const sentsContainer = document.getElementById("sentences-container");
                sentsContainer.innerHTML = "";
                data.sample_sentences.forEach((sent, idx) => {
                    const p = document.createElement("p");
                    p.style.marginBottom = "0.6rem";
                    p.innerHTML = `<strong style="color: var(--accent-cyan); font-family: var(--font-mono);">[Vector ${idx + 1}]:</strong> ${sent}`;
                    sentsContainer.appendChild(p);
                });
            }
        } catch (err) {
            console.error("Analysis Error:", err);
        }
    }

    // Minimum Edit Distance
    btnMedCalc.addEventListener("click", async () => {
        const s1 = medSourceInput.value.trim();
        const s2 = medTargetInput.value.trim();
        if (!s1 || !s2) {
            alert("Please provide both terms for edit distance computation.");
            return;
        }

        try {
            const res = await fetch("/api/edit-distance", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ source: s1, target: s2 })
            });
            const data = await res.json();
            if (data.success) {
                medResultEl.innerHTML = `
                    <div style="background: rgba(52, 211, 153, 0.08); border: 1px solid var(--accent-emerald); padding: 0.85rem; border-radius: 6px; color: var(--accent-emerald); font-size: 0.85rem;">
                        ✓ Dynamic Programming Minimum Edit Distance between <strong>"${data.source}"</strong> and <strong>"${data.target}"</strong> = <strong>${data.distance}</strong> operations (Ins=1, Del=1, Sub=2).
                    </div>
                `;
            }
        } catch (err) {
            medResultEl.textContent = "Calculation error: " + err;
        }
    });

    // Copy to Clipboard
    btnCopy.addEventListener("click", () => {
        if (!summaryOutput.textContent) return;
        navigator.clipboard.writeText(summaryOutput.textContent)
            .then(() => {
                const originalText = btnCopy.textContent;
                btnCopy.textContent = "Copied!";
                setTimeout(() => { btnCopy.textContent = originalText; }, 2000);
            })
            .catch(err => alert("Copy failed: " + err));
    });

    // Download Report
    btnDownload.addEventListener("click", () => {
        if (!currentSummaryData) return;
        const report = 
`====================================================
          TEXT SUMMARIZATION EXECUTIVE REPORT
====================================================
Algorithm Engine      : ${currentSummaryData.method}
Source Word Count     : ${currentSummaryData.compression.original_words}
Summary Word Count    : ${currentSummaryData.compression.summary_words}
Compression Ratio     : ${(currentSummaryData.compression.compression_ratio * 100).toFixed(1)}%
Information Reduction : ${currentSummaryData.compression.reduction_percentage}%
====================================================

SYNTHESIZED ESSENCE:
${currentSummaryData.summary}
`;
        const blob = new Blob([report], { type: "text/plain" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "executive_summary_report.txt";
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
    });

    // Editorial Tabs
    const tabLinks = document.querySelectorAll(".tab-link");
    const tabPanels = document.querySelectorAll(".tab-panel");

    tabLinks.forEach(link => {
        link.addEventListener("click", () => {
            const targetTab = link.getAttribute("data-tab");
            tabLinks.forEach(l => l.classList.remove("active"));
            tabPanels.forEach(p => p.classList.remove("active"));

            link.classList.add("active");
            document.getElementById(targetTab).classList.add("active");
        });
    });
});
