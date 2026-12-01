document.addEventListener("DOMContentLoaded", () => {
    const textInput = document.getElementById("text-input");
    const btnAnalyze = document.getElementById("btn-analyze");
    const btnClear = document.getElementById("btn-clear");

    const statWords = document.getElementById("stat-words");
    const statLines = document.getElementById("stat-lines");
    const statChars = document.getElementById("stat-chars");

    const statusBox = document.getElementById("status-box");
    const resultsSection = document.getElementById("results-section");

    const resAiPercent = document.getElementById("res-ai-percent");
    const resAiBar = document.getElementById("res-ai-bar");
    const resNote = document.getElementById("res-note");
    const confidenceBadge = document.getElementById("confidence-badge");

    const resWords = document.getElementById("res-words");
    const resSentences = document.getElementById("res-sentences");
    const resMean = document.getElementById("res-mean");
    const resStd = document.getElementById("res-std");
    const resBurstiness = document.getElementById("res-burstiness");
    const resPerplexity = document.getElementById("res-perplexity");
    const resLog = document.getElementById("res-log");
    const resTtr = document.getElementById("res-ttr");
    const resWordLen = document.getElementById("res-word-len");
    const resPplStd = document.getElementById("res-ppl-std");

    function updateEditorCounters() {
        const text = textInput.value;
        const chars = text.length;
        const lines = text.length === 0 ? 1 : text.split("\n").length;
        const words = text.trim() === "" ? 0 : text.trim().split(/\s+/).length;

        statWords.textContent = `Słów: ${words}`;
        statLines.textContent = `Linii: ${lines}`;
        statChars.textContent = `Znaków: ${chars} / 20000`;
    }

    function showStatus(message, isError = false) {
        statusBox.textContent = message;
        statusBox.classList.remove("hidden", "error");
        if (isError) {
            statusBox.classList.add("error");
        }
    }

    function hideStatus() {
        statusBox.classList.add("hidden");
        statusBox.textContent = "";
    }

    btnAnalyze.addEventListener("click", async () => {
        const text = textInput.value.trim();
        if (!text) {
            showStatus("Wklej najpierw tekst do przeanalizowania.", true);
            return;
        }

        hideStatus();
        btnAnalyze.disabled = true;
        btnAnalyze.textContent = "Analizowanie...";
        showStatus("Trwa obliczanie metryk i perplexity (pierwsze uruchomienie może chwilę potrwać)...");

        try {
            const response = await fetch("/api/analyze", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ text }),
            });

            const data = await response.json();

            if (!response.ok) {
                showStatus(data.error || "Wystąpił błąd podczas analizy.", true);
                return;
            }

            hideStatus();
            resultsSection.classList.remove("hidden");

            resAiPercent.textContent = `${data.ai_percent}%`;
            resAiBar.style.width = `${data.ai_percent}%`;
            resNote.textContent = data.note;
            confidenceBadge.textContent = `Pewność: ${data.confidence}`;

            resWords.textContent = data.word_count;
            resSentences.textContent = data.sentence_count;
            resMean.textContent = data.mean;
            resStd.textContent = data.std_dev;
            resBurstiness.textContent = data.burstiness;
            resPerplexity.textContent = data.perplexity;
            resTtr.textContent = data.ttr;
            resWordLen.textContent = data.avg_word_len;
            resPplStd.textContent = data.ppl_std;

            const timestamp = new Date().toLocaleTimeString("pl-PL");
            resLog.textContent =
          `     [${timestamp}] Zakończono analizę poprawnie.\n` +
                `Długości zdań (w słowach): [${data.lengths.join(", ")}]\n` +
                `Średnia zdania: ${data.mean} | Std: ${data.std_dev} | ` +
                `Burstiness: ${data.burstiness} | Perplexity: ${data.perplexity}\n` +
                `TTR: ${data.ttr} | Śr. długość słowa: ${data.avg_word_len} | ` +
                `Interpunkcja / 100 słów: ${data.punct_per_100_words}\n` +
                `Rozrzut PPL (próbka ${data.sampled_sentences} zdań): min=${data.ppl_min}, ` +
                `max=${data.ppl_max}, std=${data.ppl_std}\n` +
                `Szacunek AI: ${data.ai_percent}% (${data.confidence})`;
        } catch (err) {
            showStatus("Błąd połączenia z lokalnym serwerem Flask.", true);
        } finally {
            btnAnalyze.disabled = false;
            btnAnalyze.textContent = "Analizuj tekst";
        }
    });

    // Przycisk Wyczyść: kasuje tekst, liczniki, status, wyniki i logi
    btnClear.addEventListener("click", () => {
        textInput.value = "";
        updateEditorCounters();
        hideStatus();
        resultsSection.classList.add("hidden");
        resLog.textContent = "";
        resAiBar.style.width = "0%";
        textInput.focus();
    });

    textInput.addEventListener("input", updateEditorCounters);
    updateEditorCounters();
});
