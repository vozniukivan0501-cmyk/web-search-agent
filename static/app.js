// ─── DOM Elements ───
const modelBadge = document.getElementById('modelBadge');
const apiKeyDrawerToggle = document.getElementById('apiKeyDrawerToggle');
const apiKeyDrawer = document.getElementById('apiKeyDrawer');
const apiKeyIndicator = document.getElementById('apiKeyIndicator');
const apiKeyStatusLabel = document.getElementById('apiKeyStatusLabel');
const apiKeyHint = document.getElementById('apiKeyHint');
const apiKeyInput = document.getElementById('apiKeyInput');
const toggleApiKeyBtn = document.getElementById('toggleApiKey');
const clearApiKeyBtn = document.getElementById('clearApiKey');
const themeToggle = document.getElementById('themeToggle');
const themeToggleLabel = document.getElementById('themeToggleLabel');

const introBlock = document.getElementById('introBlock');
const queryInput = document.getElementById('queryInput');
const clearQueryBtn = document.getElementById('clearQueryBtn');
const searchBtn = document.getElementById('searchBtn');
const examplesList = document.getElementById('examplesList');

const errorSection = document.getElementById('errorSection');
const errorMessage = document.getElementById('errorMessage');
const dismissErrorBtn = document.getElementById('dismissErrorBtn');

const statusSection = document.getElementById('statusSection');
const traceToggle = document.getElementById('traceToggle');
const traceSummary = document.getElementById('traceSummary');
const elapsedTimer = document.getElementById('elapsedTimer');
const statusTimeline = document.getElementById('statusTimeline');

const resultSection = document.getElementById('resultSection');
const resultMeta = document.getElementById('resultMeta');
const copyAnswerBtn = document.getElementById('copyAnswerBtn');
const answerContent = document.getElementById('answerContent');
const sourcesCard = document.getElementById('sourcesCard');
const sourcesCount = document.getElementById('sourcesCount');
const sourcesList = document.getElementById('sourcesList');
const reasoningCard = document.getElementById('reasoningCard');
const reasoningCount = document.getElementById('reasoningCount');
const reasoningToggle = document.getElementById('reasoningToggle');
const reasoningToggleLabel = document.getElementById('reasoningToggleLabel');
const reasoningContent = document.getElementById('reasoningContent');

// ─── State ───
let hasServerDefaultKey = false;
let currentAnswerMarkdown = '';
let statusStepCounter = 0;
let timerInterval = null;
let searchStartTime = 0;
let isSearching = false;

// ─── Theme Toggle ───
function syncThemeLabel() {
    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    themeToggleLabel.textContent = isDark ? 'Light' : 'Dark';
}

syncThemeLabel();

themeToggle.addEventListener('click', () => {
    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    if (isDark) {
        document.documentElement.removeAttribute('data-theme');
        localStorage.setItem('search_agent_theme', 'light');
    } else {
        document.documentElement.setAttribute('data-theme', 'dark');
        localStorage.setItem('search_agent_theme', 'dark');
    }
    syncThemeLabel();
});

// ─── API Key Drawer & Persistence ───
const savedKey = localStorage.getItem('google_api_key');
if (savedKey) {
    apiKeyInput.value = savedKey;
}

function updateApiKeyUI() {
    const hasLocalKey = Boolean(apiKeyInput.value.trim());
    clearApiKeyBtn.hidden = !hasLocalKey;

    apiKeyIndicator.classList.remove('is-active', 'is-missing');
    if (hasLocalKey) {
        apiKeyIndicator.classList.add('is-active');
        apiKeyStatusLabel.textContent = 'Custom Key';
        apiKeyHint.textContent = 'Using your custom key stored locally in this browser.';
    } else if (hasServerDefaultKey) {
        apiKeyIndicator.classList.add('is-active');
        apiKeyStatusLabel.textContent = 'Server Key';
        apiKeyHint.textContent = 'Server default key is active. Enter your own key to override it.';
    } else {
        apiKeyIndicator.classList.add('is-missing');
        apiKeyStatusLabel.textContent = 'API Key Required';
        apiKeyHint.textContent = 'No server key configured. Enter a Google AI API key to run searches.';
    }
}

function setApiKeyDrawerOpen(open) {
    apiKeyDrawer.hidden = !open;
    apiKeyDrawerToggle.setAttribute('aria-expanded', String(open));
}

apiKeyDrawerToggle.addEventListener('click', () => {
    const nextOpen = apiKeyDrawer.hidden;
    setApiKeyDrawerOpen(nextOpen);
    if (nextOpen) {
        apiKeyInput.focus();
    }
});

apiKeyInput.addEventListener('input', () => {
    const val = apiKeyInput.value.trim();
    if (val) {
        localStorage.setItem('google_api_key', val);
    } else {
        localStorage.removeItem('google_api_key');
    }
    updateApiKeyUI();
});

toggleApiKeyBtn.addEventListener('click', () => {
    const isPassword = apiKeyInput.type === 'password';
    apiKeyInput.type = isPassword ? 'text' : 'password';
    toggleApiKeyBtn.textContent = isPassword ? 'Hide' : 'Show';
});

clearApiKeyBtn.addEventListener('click', () => {
    apiKeyInput.value = '';
    localStorage.removeItem('google_api_key');
    updateApiKeyUI();
    apiKeyInput.focus();
});

async function checkServerConfig() {
    try {
        const res = await fetch('/api/config');
        if (res.ok) {
            const data = await res.json();
            hasServerDefaultKey = Boolean(data.has_default_api_key);
            if (data.model) {
                modelBadge.textContent = String(data.model).replace(/^models\//, '');
            }
            updateApiKeyUI();
            if (!hasServerDefaultKey && !apiKeyInput.value.trim()) {
                setApiKeyDrawerOpen(true);
            }
        }
    } catch (err) {
        console.warn('Could not check server configuration:', err);
        updateApiKeyUI();
    }
}

updateApiKeyUI();
checkServerConfig();

// ─── Markdown Rendering ───
marked.setOptions({
    breaks: true,
    gfm: true
});

// ─── Composer Controls ───
function syncClearQueryBtn() {
    clearQueryBtn.hidden = !queryInput.value.trim();
}

queryInput.addEventListener('input', syncClearQueryBtn);

clearQueryBtn.addEventListener('click', () => {
    queryInput.value = '';
    syncClearQueryBtn();
    queryInput.focus();
});

queryInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        if (!isSearching) {
            runSearch();
        }
    }
});

examplesList.querySelectorAll('.example-row').forEach((btn) => {
    btn.addEventListener('click', () => {
        const exampleQuery = btn.getAttribute('data-query') || '';
        queryInput.value = exampleQuery;
        syncClearQueryBtn();
        if (apiKeyInput.value.trim() || hasServerDefaultKey) {
            runSearch();
        } else {
            setApiKeyDrawerOpen(true);
            apiKeyInput.focus();
        }
    });
});

// ─── Trace & Reasoning Accordions ───
traceToggle.addEventListener('click', () => {
    const collapsed = statusSection.classList.toggle('is-collapsed');
    traceToggle.setAttribute('aria-expanded', String(!collapsed));
});

reasoningToggle.addEventListener('click', () => {
    const collapsed = reasoningContent.classList.toggle('collapsed');
    reasoningToggle.classList.toggle('collapsed', collapsed);
    reasoningToggle.setAttribute('aria-expanded', String(!collapsed));
    reasoningToggleLabel.textContent = collapsed ? 'Show' : 'Hide';
});

dismissErrorBtn.addEventListener('click', () => {
    errorSection.hidden = true;
});

// ─── Copy Markdown ───
copyAnswerBtn.addEventListener('click', async () => {
    if (!currentAnswerMarkdown) return;
    try {
        await navigator.clipboard.writeText(currentAnswerMarkdown);
        copyAnswerBtn.textContent = 'Copied';
        setTimeout(() => {
            copyAnswerBtn.textContent = 'Copy Markdown';
        }, 1600);
    } catch {
        copyAnswerBtn.textContent = 'Copy Failed';
        setTimeout(() => {
            copyAnswerBtn.textContent = 'Copy Markdown';
        }, 1600);
    }
});

// ─── Search Execution ───
searchBtn.addEventListener('click', runSearch);

async function runSearch() {
    const query = queryInput.value.trim();
    const apiKey = apiKeyInput.value.trim();

    if (!apiKey && !hasServerDefaultKey) {
        setApiKeyDrawerOpen(true);
        showError('Enter a Google AI API key before running a search.');
        apiKeyInput.focus();
        return;
    }

    if (!query) {
        showError('Enter a search query.');
        queryInput.focus();
        return;
    }

    // Prepare workspace
    setLoading(true);
    hideError();
    resultSection.hidden = true;
    introBlock.classList.add('is-compact');
    examplesList.hidden = true;

    statusSection.hidden = false;
    statusSection.classList.remove('is-collapsed');
    traceToggle.setAttribute('aria-expanded', 'true');
    statusTimeline.innerHTML = '';
    statusStepCounter = 0;
    traceSummary.textContent = 'running';
    startTimer();

    addStatus('Starting search agent...', 'init', true);

    try {
        const payload = {
            query: query,
            api_key: apiKey ? apiKey : null
        };

        const response = await fetch('/api/search/stream', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        if (!response.ok) {
            const err = await response.json().catch(() => ({ detail: response.statusText }));
            throw new Error(err.detail || 'Search request failed.');
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder('utf-8');
        let buffer = '';
        let receivedFinal = false;

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n');
            buffer = lines.pop();

            for (const line of lines) {
                if (!line.startsWith('data: ')) continue;
                const dataStr = line.substring(6).trim();
                if (!dataStr) continue;

                let data;
                try {
                    data = JSON.parse(dataStr);
                } catch {
                    continue;
                }

                if (data.type === 'status') {
                    addStatus(data.message, data.node || 'step', true);
                } else if (data.type === 'error') {
                    throw new Error(data.message || 'Agent encountered an error.');
                } else if (data.type === 'final') {
                    receivedFinal = true;
                    displayResult(data);
                }
            }
        }

        if (!receivedFinal) {
            finalizeActiveStatuses();
            traceSummary.textContent = `${statusStepCounter} events`;
        }
    } catch (err) {
        finalizeActiveStatuses();
        traceSummary.textContent = 'failed';
        showError(err.message || 'Unexpected error during search.');
    } finally {
        stopTimer();
        setLoading(false);
    }
}

function setLoading(loading) {
    isSearching = loading;
    searchBtn.disabled = loading;
    clearQueryBtn.disabled = loading;
    searchBtn.querySelector('.btn-text').hidden = loading;
    searchBtn.querySelector('.btn-loading').hidden = !loading;
}

function startTimer() {
    stopTimer();
    searchStartTime = performance.now();
    elapsedTimer.textContent = '0.0s';
    timerInterval = setInterval(() => {
        const secs = (performance.now() - searchStartTime) / 1000;
        elapsedTimer.textContent = `${secs.toFixed(1)}s`;
    }, 100);
}

function stopTimer() {
    if (timerInterval) {
        clearInterval(timerInterval);
        timerInterval = null;
    }
    if (searchStartTime) {
        const secs = (performance.now() - searchStartTime) / 1000;
        elapsedTimer.textContent = `${secs.toFixed(1)}s`;
    }
}

function finalizeActiveStatuses() {
    statusTimeline.querySelectorAll('.status-item.is-active').forEach((row) => {
        row.classList.remove('is-active');
    });
    statusTimeline.querySelectorAll('.status-marker.active').forEach((marker) => {
        marker.classList.remove('active');
        marker.classList.add('done');
    });
}

function addStatus(message, node = 'step', active = false) {
    finalizeActiveStatuses();
    statusStepCounter += 1;

    const item = document.createElement('div');
    item.className = `status-item${active ? ' is-active' : ''}`;
    item.innerHTML = `
        <span class="status-step-num">${String(statusStepCounter).padStart(2, '0')}</span>
        <span class="status-node">${escapeHtml(formatNodeLabel(node))}</span>
        <span class="status-msg">${escapeHtml(message)}</span>
        <span class="status-marker ${active ? 'active' : 'done'}" aria-hidden="true"></span>
    `;
    statusTimeline.appendChild(item);
    statusTimeline.scrollTop = statusTimeline.scrollHeight;
}

function formatNodeLabel(node) {
    if (!node) return 'STEP';
    return String(node).replace(/_/g, ' ').slice(0, 10).toUpperCase();
}

function showError(msg) {
    errorSection.hidden = false;
    errorMessage.textContent = msg;
}

function hideError() {
    errorSection.hidden = true;
}

function displayResult(result) {
    addStatus('Search complete.', 'done', false);
    traceSummary.textContent = `complete · ${statusStepCounter} events`;

    // Collapse execution trace cleanly once answer arrives so reading comes first
    statusSection.classList.add('is-collapsed');
    traceToggle.setAttribute('aria-expanded', 'false');

    // Answer (sanitize parsed Markdown HTML against XSS)
    currentAnswerMarkdown = result.answer || 'No answer generated.';
    resultSection.hidden = false;
    const rawHtml = marked.parse(currentAnswerMarkdown);
    if (typeof DOMPurify !== 'undefined') {
        answerContent.innerHTML = DOMPurify.sanitize(rawHtml);
    } else {
        answerContent.innerHTML = escapeHtml(currentAnswerMarkdown);
    }

    // Ensure external links open safely in new tab
    answerContent.querySelectorAll('a').forEach((link) => {
        link.setAttribute('target', '_blank');
        link.setAttribute('rel', 'noopener noreferrer');
    });

    // Syntax highlight code blocks
    answerContent.querySelectorAll('pre code').forEach((block) => {
        hljs.highlightElement(block);
    });

    // Metadata tag
    const metaParts = [];
    if (typeof result.steps_taken === 'number' && result.steps_taken > 0) {
        metaParts.push(`${result.steps_taken} ${result.steps_taken === 1 ? 'cycle' : 'cycles'}`);
    }
    if (result.sources && result.sources.length > 0) {
        metaParts.push(`${result.sources.length} ${result.sources.length === 1 ? 'source' : 'sources'}`);
    }
    if (metaParts.length > 0) {
        resultMeta.textContent = metaParts.join(' · ');
        resultMeta.hidden = false;
    } else {
        resultMeta.hidden = true;
    }

    // Sources
    if (result.sources && result.sources.length > 0) {
        sourcesCard.hidden = false;
        sourcesCount.textContent = String(result.sources.length).padStart(2, '0');
        sourcesList.innerHTML = result.sources.map((s, idx) => {
            const safeUrl = sanitizeUrl(s.url);
            const domain = extractDomain(s.url);
            return `
                <a class="source-item" href="${escapeHtml(safeUrl)}" target="_blank" rel="noopener noreferrer">
                    <span class="source-index">[${String(idx + 1).padStart(2, '0')}]</span>
                    <span class="source-body">
                        <span class="source-title">${escapeHtml(s.title || domain || 'Untitled Source')}</span>
                        <span class="source-url">${escapeHtml(s.url || '')}</span>
                    </span>
                    <span class="source-domain">${escapeHtml(domain)}</span>
                </a>
            `;
        }).join('');
    } else {
        sourcesCard.hidden = true;
    }

    // Reasoning Steps
    if (result.reasoning_steps && result.reasoning_steps.length > 0) {
        reasoningCard.hidden = false;
        reasoningCount.textContent = `${result.reasoning_steps.length} steps`;
        reasoningContent.innerHTML = result.reasoning_steps.map((step, idx) => `
            <div class="reasoning-step">
                <span class="reasoning-step-idx">${String(idx + 1).padStart(2, '0')}</span>
                <span>${escapeHtml(step)}</span>
            </div>
        `).join('');
        // Start collapsed so page stays clean
        reasoningContent.classList.add('collapsed');
        reasoningToggle.classList.add('collapsed');
        reasoningToggle.setAttribute('aria-expanded', 'false');
        reasoningToggleLabel.textContent = 'Show';
    } else {
        reasoningCard.hidden = true;
    }
}

function extractDomain(url) {
    try {
        return new URL(url).hostname.replace(/^www\./, '');
    } catch {
        return 'link';
    }
}

function sanitizeUrl(url) {
    if (!url) return '#';
    const trimmed = String(url).trim();
    if (/^https?:\/\//i.test(trimmed)) {
        return trimmed;
    }
    return '#';
}

function escapeHtml(str) {
    if (!str) return '';
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
}
