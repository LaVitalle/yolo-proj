(function () {
    "use strict";

    var chatHistory = [];

    var inputEl = document.getElementById("chat-question");
    var sendBtn = document.getElementById("chat-send-button");
    var statusEl = document.getElementById("chat-status");
    var responseEl = document.getElementById("chat-response");

    if (inputEl) {
        inputEl.addEventListener("keydown", function (event) {
            if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                sendQuestion();
            }
        });
    }

    function setStatus(message, kind) {
        if (!statusEl) return;
        statusEl.textContent = message;
        statusEl.classList.remove("error", "success");
        if (kind === "error") statusEl.classList.add("error");
        if (kind === "success") statusEl.classList.add("success");
    }

    function setResponse(text, isPlaceholder) {
        if (!responseEl) return;
        responseEl.textContent = text;
        if (isPlaceholder) {
            responseEl.classList.add("placeholder");
        } else {
            responseEl.classList.remove("placeholder");
        }
    }

    function appendToResponse(chunk) {
        if (!responseEl) return;
        if (responseEl.classList.contains("placeholder")) {
            responseEl.classList.remove("placeholder");
            responseEl.textContent = "";
        }
        responseEl.textContent += chunk;
    }

    function lockUI(locked) {
        if (sendBtn) sendBtn.disabled = locked;
        if (inputEl) inputEl.disabled = locked;
    }

    async function sendQuestion() {
        if (!inputEl) return;
        var question = inputEl.value.trim();
        if (!question) {
            setStatus("Digite uma pergunta antes de enviar.", "error");
            return;
        }

        lockUI(true);
        setStatus("Consultando agente...", null);
        setResponse("", false);

        try {
            var response = await fetch("/chat/stream", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ message: question, history: chatHistory }),
            });

            if (!response.ok || !response.body) {
                throw new Error("HTTP " + response.status);
            }

            var reader = response.body.getReader();
            var decoder = new TextDecoder();
            var buffer = "";
            var finalAnswer = "";
            var agentName = "Agente";
            var elapsed = null;

            while (true) {
                var chunk = await reader.read();
                if (chunk.done) break;
                buffer += decoder.decode(chunk.value, { stream: true });

                var lines = buffer.split("\n");
                buffer = lines.pop();

                for (var i = 0; i < lines.length; i++) {
                    var raw = lines[i].trim();
                    if (!raw) continue;

                    try {
                        var event = JSON.parse(raw);
                    } catch (err) {
                        continue;
                    }

                    if (event.type === "token") {
                        appendToResponse(event.content || "");
                    } else if (event.type === "done") {
                        finalAnswer = event.answer || responseEl.textContent;
                        agentName = event.agent || agentName;
                        elapsed = event.elapsed_seconds;
                    } else if (event.type === "error") {
                        throw new Error(event.error || "Erro no agente.");
                    }
                }
            }

            chatHistory.push({ role: "user", content: question });
            chatHistory.push({ role: "assistant", content: finalAnswer || responseEl.textContent });

            inputEl.value = "";
            var elapsedTxt = elapsed !== null ? " em " + elapsed + "s" : "";
            setStatus("Resposta de " + agentName + elapsedTxt + ".", "success");
        } catch (err) {
            setResponse("Falha ao consultar o agente: " + err.message, false);
            setStatus("Erro ao consultar o agente.", "error");
        } finally {
            lockUI(false);
            if (inputEl) inputEl.focus();
        }
    }

    window.sendQuestion = sendQuestion;

    async function refreshCameraStatus() {
        try {
            var res = await fetch("/camera/status");
            if (!res.ok) return;
            var data = await res.json();
            var pills = document.querySelectorAll(".status-pill");
            if (pills.length > 0) {
                pills[0].textContent = "Camera " + (data.online ? "online" : "standby");
                pills[0].classList.toggle("online", !!data.online);
                pills[0].classList.toggle("offline", !data.online);
            }
        } catch (_) {}
    }

    function escapeHtml(value) {
        return String(value)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    function renderLatestEvent(event) {
        var container = document.getElementById("latest-event-container");
        if (!container) return;

        if (!event) {
            container.innerHTML = '<div class="empty-state">Ainda nao ha eventos registrados no painel.</div>';
            return;
        }

        var label = escapeHtml(event.label || "desconhecido");
        var pct = Math.round((event.confidence || 0) * 100);
        var time = escapeHtml(event.event_time || "sem horario");
        var id = escapeHtml(String(event.id));

        container.innerHTML =
            '<div class="summary-card">' +
                '<span class="summary-label">Objeto</span>' +
                '<strong class="summary-value">' + label + '</strong>' +
                '<span class="summary-note">Registro #' + id + ' em ' + time + '</span>' +
            '</div>' +
            '<div class="summary-card">' +
                '<span class="summary-label">Confianca</span>' +
                '<strong class="summary-value">' + pct + '%</strong>' +
                '<div class="confidence-track"><span class="confidence-fill" style="width: ' + pct + '%;"></span></div>' +
            '</div>';
    }

    function renderTimeline(events) {
        var container = document.getElementById("timeline-container");
        var countBadge = document.getElementById("timeline-count");
        if (!container) return;

        if (countBadge) {
            countBadge.textContent = "Ultimos " + events.length + " eventos";
        }

        if (events.length === 0) {
            container.innerHTML = '<div class="empty-state">Nenhum evento recente encontrado.</div>';
            return;
        }

        var html = '<div class="event-grid">';
        for (var i = 0; i < events.length; i++) {
            var ev = events[i];
            var label = escapeHtml(ev.label || "desconhecido");
            var pct = Math.round((ev.confidence || 0) * 100);
            var time = escapeHtml(ev.event_time || "sem horario");
            var id = escapeHtml(String(ev.id));
            var img = ev.image_path ? escapeHtml(ev.image_path) : null;

            html += '<article class="event-card">';
            html += '<div class="event-media">';
            html += img
                ? '<img class="event-image" src="' + img + '" alt="Evidencia do evento ' + id + '">'
                : '<div class="event-empty">Sem imagem</div>';
            html += '</div>';
            html += '<div class="event-body">';
            html += '<div class="event-top"><span class="event-label">' + label + '</span><span class="event-time">' + time + '</span></div>';
            html += '<strong class="event-id">Registro #' + id + '</strong>';
            html += '<div class="event-meta">';
            html += '<div class="meta-block"><span class="meta-label">Confianca</span><strong class="meta-value">' + pct + '%</strong></div>';
            html += '<div class="meta-block"><span class="meta-label">Tipo</span><strong class="meta-value">' + label + '</strong></div>';
            html += '</div>';
            html += '<div class="confidence-track"><span class="confidence-fill" style="width: ' + pct + '%;"></span></div>';
            if (img) {
                html += '<a class="event-link" href="' + img + '" target="_blank">Abrir evidencia</a>';
            }
            html += '</div></article>';
        }
        html += '</div>';
        container.innerHTML = html;
    }

    function updateMetric(id, value) {
        var el = document.getElementById(id);
        if (el) el.textContent = value;
    }

    async function refreshEvents() {
        try {
            var res = await fetch("/events?limit=20");
            if (!res.ok) return;
            var events = await res.json();
            renderLatestEvent(events[0] || null);
            renderTimeline(events);
            updateMetric("metric-active", events.length);
        } catch (_) {}
    }

    function renderWeather(data) {
        var container = document.getElementById("weather-container");
        var chip = document.getElementById("weather-level-chip");
        if (!container) return;

        if (!data || data.error) {
            container.innerHTML = '<div class="empty-state">Dados climaticos indisponiveis no momento.</div>';
            if (chip) { chip.textContent = "INDISPONIVEL"; chip.className = "live-chip offline"; }
            return;
        }

        var levelClass = data.alert_level === "alerta" ? "offline" : (data.alert_level === "atencao" ? "neutral" : "online");
        if (chip) {
            chip.textContent = (data.alert_level || "normal").toUpperCase();
            chip.className = "live-chip " + levelClass;
        }

        container.innerHTML =
            '<div class="summary-card">' +
                '<span class="summary-label">Condicao</span>' +
                '<strong class="summary-value">' + escapeHtml(data.description || "") + '</strong>' +
                '<span class="summary-note">' + escapeHtml(data.location || "") + ' &bull; ' + escapeHtml(data.fetched_at || "") + '</span>' +
            '</div>' +
            '<div class="mini-grid">' +
                '<div class="mini-card"><span class="mini-label">Temp</span><strong class="mini-value">' + (data.temperature_c || 0) + '°C</strong></div>' +
                '<div class="mini-card"><span class="mini-label">Umidade</span><strong class="mini-value">' + escapeHtml(data.humidity || "-") + '</strong></div>' +
                '<div class="mini-card"><span class="mini-label">Vento</span><strong class="mini-value">' + escapeHtml(data.wind || "-") + '</strong></div>' +
            '</div>';
    }

    async function refreshWeather() {
        try {
            var res = await fetch("/weather/alerts");
            if (!res.ok) return;
            var data = await res.json();
            renderWeather(data);
        } catch (_) {}
    }

    setInterval(refreshCameraStatus, 10000);
    setInterval(refreshEvents, 5000);
    setInterval(refreshWeather, 600000);
})();
