(() => {
    const ALLOWED_EXTS = [".pdf", ".csv", ".xlsx"];
    const MAX_FILE_BYTES = 50 * 1024 * 1024;

    const state = {
        documents: [],
        allDocuments: [],
        lastSummary: null,
        selectedDocId: null,
        selectedDoc: null,
        selectedFiles: [],
        qaSelectedDocIds: [],
        complianceSelectedDocIds: [],
        auditTrailExpanded: false,
        fetchAbort: null,
        searchTimer: null,
        currentView: "overview",
        charts: {},
    };

    const VIEW_TITLES = {
        overview: "Overview & File Upload",
        vault: "Unified Financial Vault",
        forensics: "ML Risk & 4.2 Forensics",
        data: "Data Explorer & CoA Categorization",
        briefing: "Groq AI Audit Briefing",
        review: "Human Review & Audit Trail",
        reconcile: "Automated Bank-to-Ledger Reconciliation",
        copilot: "AuditAI Cross-Document Copilot",
    };

    const DOC_BOUND_VIEWS = new Set(["forensics", "data", "briefing", "review"]);

    const el = {
        refreshBtn: document.getElementById("refreshBtn"),
        quickUploadBtn: document.getElementById("quickUploadBtn"),
        topbarViewTitle: document.getElementById("topbarViewTitle"),
        navVaultCount: document.getElementById("navVaultCount"),
        activeDocBar: document.getElementById("activeDocBar"),
        activeDocSwitcher: document.getElementById("activeDocSwitcher"),
        kpiTotalDocs: document.getElementById("kpiTotalDocs"),
        kpiTotalPages: document.getElementById("kpiTotalPages"),
        kpiReadiness: document.getElementById("kpiReadiness"),
        kpiReadinessLabel: document.getElementById("kpiReadinessLabel"),
        readinessRingCircle: document.getElementById("readinessRingCircle"),
        sidebarReadiness: document.getElementById("sidebarReadiness"),
        cashFlowChart: document.getElementById("cashFlowChart"),
        expenseDistChart: document.getElementById("expenseDistChart"),
        unresolvedRiskChart: document.getElementById("unresolvedRiskChart"),
        workspaceNav: document.getElementById("workspaceNav"),
        kpiFlagged: document.getElementById("kpiFlagged"),
        kpiAvgRisk: document.getElementById("kpiAvgRisk"),
        kpiTotalValue: document.getElementById("kpiTotalValue"),
        pdfUploadForm: document.getElementById("pdfUploadForm"),
        docTypeSelect: document.getElementById("docTypeSelect"),
        dropZone: document.getElementById("dropZone"),
        pdfFileInput: document.getElementById("pdfFileInput"),
        selectedFilesList: document.getElementById("selectedFilesList"),
        uploadSubmitBtn: document.getElementById("uploadSubmitBtn"),
        clearFileBtn: document.getElementById("clearFileBtn"),
        uploadStatusBanner: document.getElementById("uploadStatusBanner"),
        barHighRisk: document.getElementById("barHighRisk"),
        barMedRisk: document.getElementById("barMedRisk"),
        barLowRisk: document.getElementById("barLowRisk"),
        countHighRisk: document.getElementById("countHighRisk"),
        countMedRisk: document.getElementById("countMedRisk"),
        countLowRisk: document.getElementById("countLowRisk"),
        formatBreakdown: document.getElementById("formatBreakdown"),
        docTypeBreakdown: document.getElementById("docTypeBreakdown"),
        reviewBreakdown: document.getElementById("reviewBreakdown"),
        modelsBreakdown: document.getElementById("modelsBreakdown"),
        searchInput: document.getElementById("searchInput"),
        filterFormat: document.getElementById("filterFormat"),
        filterDocType: document.getElementById("filterDocType"),
        filterRiskLevel: document.getElementById("filterRiskLevel"),
        documentsList: document.getElementById("documentsList"),
        inspectorTitle: document.getElementById("inspectorTitle"),
        inspectorSubtitle: document.getElementById("inspectorSubtitle"),
        inspectorQuickActions: document.getElementById("inspectorQuickActions"),
        viewOriginalPdfLink: document.getElementById("viewOriginalPdfLink"),
        printableReportLink: document.getElementById("printableReportLink"),
        exportCsvLink: document.getElementById("exportCsvLink"),
        deleteDocBtn: document.getElementById("deleteDocBtn"),
        inspectorEmpty: document.getElementById("inspectorEmpty"),
        inspectorContent: document.getElementById("inspectorContent"),
        signalsGrid: document.getElementById("signalsGrid"),
        mlRiskCard: document.getElementById("mlRiskCard"),
        mlModelBadge: document.getElementById("mlModelBadge"),
        mlSummaryStats: document.getElementById("mlSummaryStats"),
        mlSummaryChips: document.getElementById("mlSummaryChips"),
        mlRiskTiersBar: document.getElementById("mlRiskTiersBar"),
        mlForensicMatrix: document.getElementById("mlForensicMatrix"),
        mlModelNotes: document.getElementById("mlModelNotes"),
        mlTopRowsWrapper: document.getElementById("mlTopRowsWrapper"),
        mlTopRowsTable: document.getElementById("mlTopRowsTable"),
        benfordCard: document.getElementById("benfordCard"),
        benfordConformityBadge: document.getElementById("benfordConformityBadge"),
        benfordStatsLabel: document.getElementById("benfordStatsLabel"),
        benfordBarsChart: document.getElementById("benfordBarsChart"),
        normalizationCard: document.getElementById("normalizationCard"),
        downloadNormalizedLink: document.getElementById("downloadNormalizedLink"),
        normalizationSummary: document.getElementById("normalizationSummary"),
        normalizationIssuesList: document.getElementById("normalizationIssuesList"),
        coaCard: document.getElementById("coaCard"),
        coaModelBadge: document.getElementById("coaModelBadge"),
        coaStatsLabel: document.getElementById("coaStatsLabel"),
        coaSummaryChips: document.getElementById("coaSummaryChips"),
        coaNotes: document.getElementById("coaNotes"),
        coaTableWrapper: document.getElementById("coaTableWrapper"),
        coaBreakdownTable: document.getElementById("coaBreakdownTable"),
        aiInsightModelBadge: document.getElementById("aiInsightModelBadge"),
        runAiAuditBtn: document.getElementById("runAiAuditBtn"),
        aiInsightBody: document.getElementById("aiInsightBody"),
        flagsList: document.getElementById("flagsList"),
        reconcileForm: document.getElementById("reconcileForm"),
        reconBankSelect: document.getElementById("reconBankSelect"),
        reconLedgerSelect: document.getElementById("reconLedgerSelect"),
        reconToleranceInput: document.getElementById("reconToleranceInput"),
        reconcileBtn: document.getElementById("reconcileBtn"),
        reconResultsBox: document.getElementById("reconResultsBox"),
        reconKpiRow: document.getElementById("reconKpiRow"),
        reconTablesGrid: document.getElementById("reconTablesGrid"),
        tablePreviewWrapper: document.getElementById("tablePreviewWrapper"),
        tableStatsLabel: document.getElementById("tableStatsLabel"),
        tableRangeForm: document.getElementById("tableRangeForm"),
        tableSearchInput: document.getElementById("tableSearchInput"),
        tableStartRow: document.getElementById("tableStartRow"),
        tableEndRow: document.getElementById("tableEndRow"),
        tableLoadRangeBtn: document.getElementById("tableLoadRangeBtn"),
        tablePrevRangeBtn: document.getElementById("tablePrevRangeBtn"),
        tableNextRangeBtn: document.getElementById("tableNextRangeBtn"),
        tableResetRangeBtn: document.getElementById("tableResetRangeBtn"),
        tableRangeNotice: document.getElementById("tableRangeNotice"),
        tablePreviewEl: document.getElementById("tablePreviewEl"),
        pageSelect: document.getElementById("pageSelect"),
        pageStats: document.getElementById("pageStats"),
        sectionRangeForm: document.getElementById("sectionRangeForm"),
        sectionStartRow: document.getElementById("sectionStartRow"),
        sectionEndRow: document.getElementById("sectionEndRow"),
        sectionLoadRangeBtn: document.getElementById("sectionLoadRangeBtn"),
        sectionPrevRangeBtn: document.getElementById("sectionPrevRangeBtn"),
        sectionNextRangeBtn: document.getElementById("sectionNextRangeBtn"),
        extractedTextBox: document.getElementById("extractedTextBox"),
        reviewReadinessCard: document.getElementById("reviewReadinessCard"),
        reviewReadinessCircle: document.getElementById("reviewReadinessCircle"),
        reviewDocReadinessValue: document.getElementById("reviewDocReadinessValue"),
        reviewReadinessVerdict: document.getElementById("reviewReadinessVerdict"),
        reviewVaultReadinessChip: document.getElementById("reviewVaultReadinessChip"),
        reviewReadinessGuidance: document.getElementById("reviewReadinessGuidance"),
        reviewAiDrivers: document.getElementById("reviewAiDrivers"),
        reviewImpactPreview: document.getElementById("reviewImpactPreview"),
        reviewQuickDecisions: document.getElementById("reviewQuickDecisions"),
        lineReviewSection: document.getElementById("lineReviewSection"),
        lineReviewSubtitle: document.getElementById("lineReviewSubtitle"),
        lineReviewProgressBadge: document.getElementById("lineReviewProgressBadge"),
        lineReviewProgressBar: document.getElementById("lineReviewProgressBar"),
        lineReviewList: document.getElementById("lineReviewList"),
        reviewFinalLockBanner: document.getElementById("reviewFinalLockBanner"),
        reviewForm: document.getElementById("reviewForm"),
        reviewStatusSelect: document.getElementById("reviewStatusSelect"),
        reviewerNotesInput: document.getElementById("reviewerNotesInput"),
        reviewSubmitBtn: document.getElementById("reviewSubmitBtn"),
        reviewResetBtn: document.getElementById("reviewResetBtn"),
        reviewSaveStatus: document.getElementById("reviewSaveStatus"),
        auditTrailCount: document.getElementById("auditTrailCount"),
        auditTrailToggleBtn: document.getElementById("auditTrailToggleBtn"),
        auditTrailList: document.getElementById("auditTrailList"),
        qaFilePicker: document.getElementById("qaFilePicker"),
        qaDropdownBtn: document.getElementById("qaDropdownBtn"),
        qaDropdownLabel: document.getElementById("qaDropdownLabel"),
        qaDropdownCount: document.getElementById("qaDropdownCount"),
        qaDropdownMenu: document.getElementById("qaDropdownMenu"),
        qaDropdownList: document.getElementById("qaDropdownList"),
        qaSelectAllBtn: document.getElementById("qaSelectAllBtn"),
        qaClearSelectionBtn: document.getElementById("qaClearSelectionBtn"),
        qaDropdownFooterCount: document.getElementById("qaDropdownFooterCount"),
        qaDropdownDoneBtn: document.getElementById("qaDropdownDoneBtn"),
        qaSelectedChips: document.getElementById("qaSelectedChips"),
        qaForm: document.getElementById("qaForm"),
        qaQuestionInput: document.getElementById("qaQuestionInput"),
        qaSubmitBtn: document.getElementById("qaSubmitBtn"),
        qaAskAllBtn: document.getElementById("qaAskAllBtn"),
        qaResponseBox: document.getElementById("qaResponseBox"),
        qaPoweredBy: document.getElementById("qaPoweredBy"),
        qaAnswerText: document.getElementById("qaAnswerText"),
        qaCitations: document.getElementById("qaCitations"),
        complianceLedgerPicker: document.getElementById("complianceLedgerPicker"),
        complianceDropdownBtn: document.getElementById("complianceDropdownBtn"),
        complianceDropdownLabel: document.getElementById("complianceDropdownLabel"),
        complianceDropdownCount: document.getElementById("complianceDropdownCount"),
        complianceDropdownMenu: document.getElementById("complianceDropdownMenu"),
        complianceDropdownList: document.getElementById("complianceDropdownList"),
        complianceSelectAllBtn: document.getElementById("complianceSelectAllBtn"),
        complianceClearSelectionBtn: document.getElementById("complianceClearSelectionBtn"),
        complianceDropdownFooterCount: document.getElementById("complianceDropdownFooterCount"),
        complianceDropdownDoneBtn: document.getElementById("complianceDropdownDoneBtn"),
        complianceSelectedChips: document.getElementById("complianceSelectedChips"),
        runComplianceBtn: document.getElementById("runComplianceBtn"),
        runAllComplianceBtn: document.getElementById("runAllComplianceBtn"),
        complianceResultsBox: document.getElementById("complianceResultsBox"),
        complianceKpiRow: document.getElementById("complianceKpiRow"),
        complianceVerdictBox: document.getElementById("complianceVerdictBox"),
        complianceFindingsList: document.getElementById("complianceFindingsList"),
    };

    function escapeHtml(value) {
        return String(value ?? "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    function formatInlineMarkdown(escapedLine, interactive = false) {
        let out = escapedLine
            .replace(/([\d\u2011-])(through|to|until)([\d\u2011-])/gi, "$1 $2 $3")
            .replace(/&lt;br\s*\/?&gt;/gi, "<br>")
            .replace(/`([^`]+)`/g, "<code>$1</code>")
            .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
            .replace(/(^|[^\*])\*([^*]+)\*(?!\*)/g, "$1<em>$2</em>")
            .replace(/\[(High|Medium|Low)\]/gi, (_, lvl) => {
                const cap = lvl.charAt(0).toUpperCase() + lvl.slice(1).toLowerCase();
                return `<span class="badge ${riskBadgeClass(cap)}">${cap}</span>`;
            })
            .replace(/\[([^\[\]]{2,70})\]/g, '<span class="md-cite">[$1]</span>');

        if (interactive) {
            // Apply dollar and Row N highlights only on text outside HTML tags
            out = out
                .split(/(<[^>]+>)/g)
                .map((seg) => {
                    if (seg.startsWith("<")) return seg;
                    return seg
                        .replace(/\$(\d[\d,]*(?:\.\d{1,2})?[kKmMbB]?)/g, '<span class="briefing-amt">$$$1</span>')
                        .replace(/\bRow\s+(\d+)\b/g, '<button type="button" class="briefing-row-pill" data-jump-row="$1">Row $1</button>');
                })
                .join("");
        }
        return out;
    }

    function _parsePipeCells(line) {
        const trimmed = line.trim();
        const inner = trimmed.replace(/^\|/, "").replace(/\|$/, "");
        return inner.split("|").map((c) => c.trim());
    }

    function _isMdSeparatorRow(line) {
        const trimmed = line.trim();
        if (!trimmed.includes("-") || !trimmed.includes("|")) return false;
        const cells = _parsePipeCells(trimmed);
        return cells.length >= 2 && cells.every((c) => /^:?-{2,}:?$/.test(c));
    }

    function renderSafeMarkdown(rawText) {
        const escaped = escapeHtml(rawText || "");
        const lines = escaped.split(/\r?\n/);
        const htmlParts = [];
        let listType = null;

        const closeList = () => {
            if (listType) {
                htmlParts.push(`</${listType}>`);
                listType = null;
            }
        };

        for (let i = 0; i < lines.length; i++) {
            const rawLine = lines[i];
            const trimmed = rawLine.trim();

            if (!trimmed) {
                closeList();
                continue;
            }

            if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
                closeList();
                if (htmlParts.length > 1) {
                    htmlParts.push('<hr class="md-hr">');
                }
                continue;
            }

            if (trimmed.includes("|") && i + 1 < lines.length && _isMdSeparatorRow(lines[i + 1])) {
                closeList();
                const headers = _parsePipeCells(trimmed);
                i += 1;
                const bodyRows = [];
                while (i + 1 < lines.length) {
                    const nextLine = lines[i + 1].trim();
                    if (!nextLine || !nextLine.includes("|")) break;
                    bodyRows.push(_parsePipeCells(nextLine));
                    i += 1;
                }
                const thHtml = headers.map((h) => `<th>${formatInlineMarkdown(h)}</th>`).join("");
                const tbHtml = bodyRows
                    .map((cells) => {
                        const padded = headers.map((_, idx) => cells[idx] ?? "");
                        return `<tr>${padded.map((c) => `<td>${formatInlineMarkdown(c)}</td>`).join("")}</tr>`;
                    })
                    .join("");
                htmlParts.push(
                    `<div class="md-table-wrap"><table class="md-table"><thead><tr>${thHtml}</tr></thead><tbody>${tbHtml}</tbody></table></div>`
                );
                continue;
            }

            const headingMatch = trimmed.match(/^(#{1,4})\s+(.*)$/);
            if (headingMatch) {
                closeList();
                const level = headingMatch[1].length;
                const cls = level <= 2 ? "md-heading md-h2" : "md-heading md-h3";
                htmlParts.push(`<div class="${cls}">${formatInlineMarkdown(headingMatch[2])}</div>`);
                continue;
            }

            const quoteMatch = trimmed.match(/^&gt;\s*(.*)$/);
            if (quoteMatch) {
                closeList();
                htmlParts.push(`<blockquote class="md-callout">${formatInlineMarkdown(quoteMatch[1])}</blockquote>`);
                continue;
            }

            const ulMatch = rawLine.match(/^\s*(?:[-*]|•)\s+(.*)$/);
            if (ulMatch) {
                if (listType !== "ul") {
                    closeList();
                    htmlParts.push('<ul class="md-list">');
                    listType = "ul";
                }
                htmlParts.push(`<li>${formatInlineMarkdown(ulMatch[1])}</li>`);
                continue;
            }

            const olMatch = rawLine.match(/^\s*\d+\.\s+(.*)$/);
            if (olMatch) {
                if (listType !== "ol") {
                    closeList();
                    htmlParts.push('<ol class="md-list">');
                    listType = "ol";
                }
                htmlParts.push(`<li>${formatInlineMarkdown(olMatch[1])}</li>`);
                continue;
            }

            closeList();
            if (/^\*\*[^*]+\*\*$/.test(trimmed)) {
                htmlParts.push(`<div class="md-doc-title">${formatInlineMarkdown(trimmed)}</div>`);
            } else {
                htmlParts.push(`<p>${formatInlineMarkdown(trimmed)}</p>`);
            }
        }

        closeList();
        return `<div class="markdown-body">${htmlParts.join("")}</div>`;
    }

    function _detectRiskTierInText(text) {
        const lower = String(text || "").toLowerCase();
        if (/\bhigh\b|100\/100|critical/.test(lower)) return "High";
        if (/\bmedium\b|\bmoderate\b/.test(lower)) return "Medium";
        if (/\blow\b|\bclean\b|\bpass\b/.test(lower)) return "Low";
        return null;
    }

    function _renderBriefingTableAsCards(headers, bodyRows) {
        const cleanHeaders = headers.map((h) => h.replace(/\*\*/g, "").trim());
        // 2-column Item | Detail overview table -> spacious Bento Key-Value grid (compact tiles paired first, wide below)
        if (cleanHeaders.length === 2) {
            const tileItems = bodyRows.map((cells) => {
                const keyTxt = (cells[0] || "").replace(/\*\*/g, "").trim();
                const valTxt = cells[1] || "";
                const plainLen = valTxt.replace(/<[^>]+>|\*\*|`/g, "").length;
                const isWide = plainLen > 95 || /parties|metadata|columns|reasons|notes|summary/i.test(keyTxt);
                return {
                    isWide,
                    html: `
                        <div class="briefing-kv-tile ${isWide ? "wide" : ""}">
                            <span class="briefing-kv-label">${keyTxt}</span>
                            <div class="briefing-kv-val">${formatInlineMarkdown(valTxt, true)}</div>
                        </div>`,
                };
            });
            const compactHtml = tileItems.filter((t) => !t.isWide).map((t) => t.html).join("");
            const wideHtml = tileItems.filter((t) => t.isWide).map((t) => t.html).join("");
            return `<div class="briefing-kv-grid">${compactHtml}${wideHtml}</div>`;
        }

        // 3+ column Findings / Next-Steps table -> stacked Finding Cards (easy to scan, zero cramped cells)
        const cards = bodyRows
            .map((cells, rowIdx) => {
                const padded = cleanHeaders.map((_, idx) => cells[idx] ?? "");
                const hasNumCol = cleanHeaders[0] === "#" || /^\d+(?:\.\d+)?$|^A\d+$/i.test(padded[0].replace(/\*\*/g, "").trim());
                const tag = hasNumCol ? padded[0].replace(/\*\*/g, "").trim() : `${rowIdx + 1}`;
                const mainIdx = hasNumCol ? 1 : 0;
                const mainBody = padded[mainIdx] || "";
                const extraFields = [];
                let tier = null;

                for (let c = mainIdx + 1; c < cleanHeaders.length; c++) {
                    const colName = cleanHeaders[c];
                    const cellVal = padded[c];
                    if (!cellVal) continue;
                    if (/risk|severity|priority|tier|status/i.test(colName)) {
                        const detected = _detectRiskTierInText(cellVal);
                        if (detected) {
                            tier = detected;
                            extraFields.push({ label: colName, val: cellVal, isTier: true });
                            continue;
                        }
                    }
                    extraFields.push({ label: colName, val: cellVal, isTier: false });
                }
                if (!tier) tier = _detectRiskTierInText(mainBody);
                const tierCls = tier ? `tier-${tier.toLowerCase()}` : "";

                return `
                    <article class="briefing-finding-card ${tierCls}">
                        <div class="briefing-finding-top">
                            <span class="briefing-tag mono">${tag}</span>
                            ${tier ? `<span class="badge ${riskBadgeClass(tier)}">${tier} Risk</span>` : ""}
                        </div>
                        <div class="briefing-finding-main">${formatInlineMarkdown(mainBody, true)}</div>
                        ${extraFields
                            .filter((f) => !f.isTier || f.val.length > 14)
                            .map(
                                (f) => `
                            <div class="briefing-finding-sub">
                                <span class="briefing-sub-label">${f.label}</span>
                                <div>${formatInlineMarkdown(f.val, true)}</div>
                            </div>`
                            )
                            .join("")}
                    </article>`;
            })
            .join("");
        return `<div class="briefing-finding-stack">${cards}</div>`;
    }

    function renderBriefingMarkdown(rawText) {
        const escaped = escapeHtml(rawText || "");
        const lines = escaped.split(/\r?\n/);

        let topTitleHtml = "";
        const sections = [];
        let currentSec = { num: "", title: "", blocks: [] };
        let bulletBuffer = [];

        const flushBullets = () => {
            if (!bulletBuffer.length) return;
            const cardsHtml = bulletBuffer
                .map((item) => {
                    const tier = _detectRiskTierInText(item.text);
                    const tierCls = tier ? `tier-${tier.toLowerCase()}` : "";
                    return `
                        <div class="briefing-bullet-card ${tierCls}">
                            ${item.num ? `<span class="briefing-tag mono">${item.num}</span>` : '<span class="briefing-bullet-dot"></span>'}
                            <div class="briefing-bullet-body">${formatInlineMarkdown(item.text, true)}</div>
                        </div>`;
                })
                .join("");
            currentSec.blocks.push(`<div class="briefing-bullet-stack">${cardsHtml}</div>`);
            bulletBuffer = [];
        };

        const pushSectionIfNonEmpty = () => {
            flushBullets();
            if (currentSec.title || currentSec.blocks.length) {
                sections.push(currentSec);
            }
        };

        for (let i = 0; i < lines.length; i++) {
            const rawLine = lines[i];
            const trimmed = rawLine.trim();
            if (!trimmed) {
                flushBullets();
                continue;
            }
            if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
                flushBullets();
                continue;
            }

            // Capture top document title once
            if (!topTitleHtml && !sections.length && !currentSec.title && !currentSec.blocks.length) {
                if (/^(?:\*\*)?(?:Audit\s+Briefing|Executive\s+Audit)/i.test(trimmed)) {
                    topTitleHtml = `<div class="briefing-hero-title">${formatInlineMarkdown(trimmed.replace(/^#{1,4}\s+/, ""), true)}</div>`;
                    continue;
                }
            }

            // Section Heading
            const headingMatch = trimmed.match(/^(#{1,4})\s+(.*)$/);
            if (headingMatch) {
                const headingText = headingMatch[2].replace(/\*\*/g, "").trim();
                const level = headingMatch[1].length;
                if (level <= 3 || /^\d+\.\s+/.test(headingText)) {
                    pushSectionIfNonEmpty();
                    const numSplit = headingText.match(/^(\d+)\.\s+(.*)$/);
                    currentSec = {
                        num: numSplit ? numSplit[1].padStart(2, "0") : String(sections.length + 1).padStart(2, "0"),
                        title: numSplit ? numSplit[2] : headingText,
                        blocks: [],
                    };
                    continue;
                }
                flushBullets();
                currentSec.blocks.push(`<div class="md-heading md-h3">${formatInlineMarkdown(headingMatch[2], true)}</div>`);
                continue;
            }

            // Markdown table -> KV grid (2 cols) or Finding Cards (3+ cols)
            if (trimmed.includes("|") && i + 1 < lines.length && _isMdSeparatorRow(lines[i + 1])) {
                flushBullets();
                const headers = _parsePipeCells(trimmed);
                i += 1;
                const bodyRows = [];
                while (i + 1 < lines.length) {
                    const nextLine = lines[i + 1].trim();
                    if (!nextLine || !nextLine.includes("|")) break;
                    bodyRows.push(_parsePipeCells(nextLine));
                    i += 1;
                }
                currentSec.blocks.push(_renderBriefingTableAsCards(headers, bodyRows));
                continue;
            }

            const ulMatch = rawLine.match(/^\s*(?:[-*]|•)\s+(.*)$/);
            if (ulMatch) {
                bulletBuffer.push({ num: "", text: ulMatch[1] });
                continue;
            }

            const olMatch = rawLine.match(/^\s*(\d+)\.\s+(.*)$/);
            if (olMatch) {
                bulletBuffer.push({ num: olMatch[1].padStart(2, "0"), text: olMatch[2] });
                continue;
            }

            const quoteMatch = trimmed.match(/^&gt;\s*(.*)$/);
            if (quoteMatch) {
                flushBullets();
                currentSec.blocks.push(`<blockquote class="md-callout">${formatInlineMarkdown(quoteMatch[1], true)}</blockquote>`);
                continue;
            }

            flushBullets();
            currentSec.blocks.push(`<p class="briefing-para">${formatInlineMarkdown(trimmed, true)}</p>`);
        }

        pushSectionIfNonEmpty();

        const sectionsHtml = sections
            .map(
                (sec) => `
                <section class="briefing-section">
                    ${sec.title
                        ? `<div class="briefing-sec-head">
                            <span class="briefing-sec-num mono">${sec.num}</span>
                            <h4>${sec.title}</h4>
                           </div>`
                        : ""}
                    <div class="briefing-sec-body">${sec.blocks.join("")}</div>
                </section>`
            )
            .join("");

        return `<div class="briefing-deck">${topTitleHtml}${sectionsHtml}</div>`;
    }

    function formatBytes(bytes) {
        if (!bytes) return "0 B";
        const units = ["B", "KB", "MB", "GB"];
        const idx = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
        return `${(bytes / Math.pow(1024, idx)).toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`;
    }

    function formatCurrency(amount) {
        return new Intl.NumberFormat("en-US", {
            style: "currency",
            currency: "USD",
            maximumFractionDigits: 2,
        }).format(Number(amount || 0));
    }

    function formatUtcDate(isoString) {
        if (!isoString) return "";
        const date = new Date(isoString);
        if (Number.isNaN(date.getTime())) return isoString;
        return date.toLocaleString();
    }

    function riskBadgeClass(level) {
        const normalized = String(level || "").toLowerCase();
        if (normalized === "high") return "badge-high";
        if (normalized === "medium") return "badge-medium";
        return "badge-low";
    }

    function showBanner(type, message) {
        el.uploadStatusBanner.className = `status-banner ${type}`;
        el.uploadStatusBanner.textContent = message;
        el.uploadStatusBanner.classList.remove("hidden");
    }

    function hideBanner() {
        el.uploadStatusBanner.classList.add("hidden");
    }

    function inferDocTypeFromFilename(filename) {
        const lower = filename.toLowerCase();
        if (lower.includes("trial") || lower.includes("balance")) return "Trial Balance";
        if (lower.includes("bank") || lower.includes("statement")) return "Bank Statement";
        if (lower.includes("ledger") || lower.endsWith(".csv") || lower.endsWith(".xlsx")) return "General Ledger";
        if (lower.includes("policy")) return "Expense Policy";
        if (lower.includes("receipt")) return "Receipt";
        if (lower.includes("report") || lower.includes("prd")) return "Financial Report";
        if (lower.includes("invoice") || lower.includes("inv")) return "Invoice";
        return null;
    }

    function setSelectedFiles(fileList) {
        hideBanner();
        const files = Array.from(fileList || []);
        if (!files.length) {
            state.selectedFiles = [];
            el.pdfFileInput.value = "";
            el.selectedFilesList.innerHTML = "";
            el.selectedFilesList.classList.add("hidden");
            el.clearFileBtn.classList.add("hidden");
            el.uploadSubmitBtn.disabled = true;
            el.uploadSubmitBtn.textContent = "Analyze & Upload";
            return;
        }

        const validFiles = [];
        for (const file of files) {
            const lower = file.name.toLowerCase();
            const hasValidExt = ALLOWED_EXTS.some((ext) => lower.endsWith(ext));
            if (!hasValidExt) {
                setSelectedFiles([]);
                showBanner("error", `Unsupported file "${file.name}". Please choose .pdf, .csv, or .xlsx files.`);
                return;
            }
            if (file.size > MAX_FILE_BYTES) {
                setSelectedFiles([]);
                showBanner("error", `"${file.name}" exceeds the 50 MB upload limit.`);
                return;
            }
            validFiles.push(file);
        }

        state.selectedFiles = validFiles;
        el.selectedFilesList.innerHTML = validFiles
            .map((f) => `<span class="selected-file">${escapeHtml(f.name)} (${formatBytes(f.size)})</span>`)
            .join("");
        el.selectedFilesList.classList.remove("hidden");
        el.clearFileBtn.classList.remove("hidden");
        el.uploadSubmitBtn.disabled = false;
        el.uploadSubmitBtn.textContent = validFiles.length > 1
            ? `Analyze & Upload ${validFiles.length} Files`
            : "Analyze & Upload";

        if (validFiles.length === 1) {
            const suggested = inferDocTypeFromFilename(validFiles[0].name);
            if (suggested) {
                el.docTypeSelect.value = suggested;
            }
        }
    }

    function renderSummary(summary) {
        if (!summary) return;
        state.lastSummary = summary;
        const total = summary.total_documents || 0;
        el.kpiTotalDocs.textContent = total;
        if (el.navVaultCount) {
            el.navVaultCount.textContent = total;
        }
        el.kpiTotalPages.textContent = `${summary.total_pages || 0} pages/sections • ${summary.total_rows || 0} table rows`;
        const riskIndex = Math.max(
            0,
            Math.min(
                100,
                Number(summary.audit_risk_score ?? 100 - Number(summary.audit_readiness_score ?? 100))
            )
        );
        const riskToneColor = riskIndex >= 50 ? "#f43f5e" : riskIndex >= 20 ? "#f59e0b" : "#10b981";
        const riskTextColor = riskIndex >= 50 ? "#fda4af" : riskIndex >= 20 ? "#fcd34d" : "#6ee7b7";
        el.kpiReadiness.textContent = riskIndex;
        el.kpiReadiness.style.color = riskTextColor;
        const readinessScore = Math.max(0, Math.min(100, Number(summary.audit_readiness_score ?? 100 - riskIndex)));
        if (el.kpiReadinessLabel) {
            el.kpiReadinessLabel.textContent = `Readiness: ${readinessScore}/100 • Risk: ${riskIndex}/100`;
        }
        if (el.sidebarReadiness) {
            el.sidebarReadiness.textContent = `${riskIndex}/100`;
            el.sidebarReadiness.style.color = riskTextColor;
        }
        if (el.readinessRingCircle) {
            const circumference = 163.36;
            const offset = circumference * (1 - riskIndex / 100);
            el.readinessRingCircle.style.strokeDashoffset = offset.toFixed(2);
            el.readinessRingCircle.style.stroke = riskToneColor;
        }
        el.kpiFlagged.textContent = summary.flagged_documents || 0;
        el.kpiAvgRisk.textContent = `Avg risk: ${summary.avg_risk_score || 0} / 100`;
        el.kpiTotalValue.textContent = formatCurrency(summary.total_detected_value || 0);

        const risks = summary.risk_breakdown || { High: 0, Medium: 0, Low: 0 };
        const pct = (count) => (total ? Math.round((count / total) * 100) : 0);

        el.countHighRisk.textContent = risks.High || 0;
        el.countMedRisk.textContent = risks.Medium || 0;
        el.countLowRisk.textContent = risks.Low || 0;
        el.barHighRisk.style.width = `${pct(risks.High || 0)}%`;
        el.barMedRisk.style.width = `${pct(risks.Medium || 0)}%`;
        el.barLowRisk.style.width = `${pct(risks.Low || 0)}%`;

        const formats = Object.entries(summary.format_breakdown || {});
        el.formatBreakdown.innerHTML = formats.length
            ? formats
                  .map(([k, v]) => `<span class="stat-chip">${escapeHtml(k)}: <strong>${v}</strong></span>`)
                  .join("")
            : `<span class="empty-muted">No files uploaded yet.</span>`;

        const docTypes = Object.entries(summary.doc_type_breakdown || {});
        el.docTypeBreakdown.innerHTML = docTypes.length
            ? docTypes
                  .map(([k, v]) => `<span class="stat-chip">${escapeHtml(k)}: <strong>${v}</strong></span>`)
                  .join("")
            : `<span class="empty-muted">No files uploaded yet.</span>`;

        const reviewEntries = Object.entries(summary.review_status_breakdown || {}).filter(([, v]) => v > 0);
        el.reviewBreakdown.innerHTML = reviewEntries.length
            ? reviewEntries
                  .map(([k, v]) => `<span class="stat-chip">${escapeHtml(k)}: <strong>${v}</strong></span>`)
                  .join("")
            : `<span class="empty-muted">Upload a file to start reviewing.</span>`;

        const models = summary.available_models || [];
        if (el.modelsBreakdown) {
            el.modelsBreakdown.innerHTML = models.length
                ? models.map((m) => `<span class="stat-chip">${escapeHtml(m)}</span>`).join("")
                : `<span class="empty-muted">No .joblib models found.</span>`;
        }

        renderOverviewCharts(summary.chart_data);
    }

    function renderOverviewCharts(chartData) {
        if (typeof window.Chart !== "function" || !chartData) return;

        const destroyOld = (key) => {
            if (state.charts[key]) {
                try {
                    state.charts[key].destroy();
                } catch (_) {
                    // Ignore destroy errors
                }
                delete state.charts[key];
            }
        };

        const tickColor = "#94a3b8";
        const gridColor = "rgba(148, 163, 184, 0.1)";

        try {
            if (el.cashFlowChart) {
                destroyOld("cashFlow");
                const cf = chartData.cash_flow || { labels: [], inflows: [], outflows: [] };
                const labels = cf.labels?.length ? cf.labels : ["No Cash Flow Data"];
                state.charts.cashFlow = new window.Chart(el.cashFlowChart.getContext("2d"), {
                    type: "bar",
                    data: {
                        labels,
                        datasets: [
                            {
                                label: "Inflows ($)",
                                data: cf.labels?.length ? cf.inflows : [0],
                                backgroundColor: "rgba(16, 185, 129, 0.72)",
                                borderColor: "#10b981",
                                borderWidth: 1,
                                borderRadius: 4,
                            },
                            {
                                label: "Outflows ($)",
                                data: cf.labels?.length ? cf.outflows : [0],
                                backgroundColor: "rgba(56, 189, 248, 0.72)",
                                borderColor: "#38bdf8",
                                borderWidth: 1,
                                borderRadius: 4,
                            },
                        ],
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: { legend: { labels: { color: tickColor, boxWidth: 12, font: { size: 11 } } } },
                        scales: {
                            x: { ticks: { color: tickColor, font: { size: 10 } }, grid: { color: gridColor } },
                            y: { ticks: { color: tickColor, font: { size: 10 } }, grid: { color: gridColor }, beginAtZero: true },
                        },
                    },
                });
            }

            if (el.expenseDistChart) {
                destroyOld("expenseDist");
                const ed = chartData.expense_distribution || { labels: [], values: [] };
                const hasData = ed.labels?.length > 0;
                state.charts.expenseDist = new window.Chart(el.expenseDistChart.getContext("2d"), {
                    type: "doughnut",
                    data: {
                        labels: hasData ? ed.labels : ["No Expenses"],
                        datasets: [
                            {
                                data: hasData ? ed.values : [1],
                                backgroundColor: hasData
                                    ? ["#38bdf8", "#818cf8", "#10b981", "#f59e0b", "#f43f5e", "#06b6d4", "#a855f7", "#64748b"]
                                    : ["rgba(148, 163, 184, 0.2)"],
                                borderColor: "#0b111e",
                                borderWidth: 2,
                            },
                        ],
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        cutout: "58%",
                        plugins: { legend: { position: "bottom", labels: { color: tickColor, boxWidth: 10, font: { size: 10 } } } },
                    },
                });
            }

            if (el.unresolvedRiskChart) {
                destroyOld("unresolvedRisk");
                const ur = chartData.unresolved_risk_items || { labels: ["High Risk", "Medium Risk", "Low Risk"], values: [0, 0, 0] };
                state.charts.unresolvedRisk = new window.Chart(el.unresolvedRiskChart.getContext("2d"), {
                    type: "bar",
                    data: {
                        labels: ur.labels || ["High Risk", "Medium Risk", "Low Risk"],
                        datasets: [
                            {
                                label: "Open Documents",
                                data: ur.values || [0, 0, 0],
                                backgroundColor: ["rgba(244, 63, 94, 0.78)", "rgba(245, 158, 11, 0.78)", "rgba(16, 185, 129, 0.78)"],
                                borderColor: ["#f43f5e", "#f59e0b", "#10b981"],
                                borderWidth: 1,
                                borderRadius: 5,
                            },
                        ],
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: { legend: { display: false } },
                        scales: {
                            x: { ticks: { color: tickColor, font: { size: 10 } }, grid: { color: gridColor } },
                            y: { ticks: { color: tickColor, precision: 0, font: { size: 10 } }, grid: { color: gridColor }, beginAtZero: true },
                        },
                    },
                });
            }
        } catch (_) {
            // Keep UI functional even if canvas API is unavailable
        }
    }

    function populateActiveDocSwitcher() {
        if (!el.activeDocSwitcher) return;
        if (!state.documents.length) {
            el.activeDocSwitcher.innerHTML = '<option value="">No uploaded files available</option>';
            el.activeDocSwitcher.disabled = true;
            return;
        }
        el.activeDocSwitcher.disabled = false;
        const placeholder = state.documents.some((d) => d.id === state.selectedDocId)
            ? ""
            : '<option value="" selected disabled>Select a file…</option>';
        el.activeDocSwitcher.innerHTML = placeholder + state.documents
            .map(
                (d) =>
                    `<option value="${escapeHtml(d.id)}" ${d.id === state.selectedDocId ? "selected" : ""}>${escapeHtml(d.filename)} (${escapeHtml(d.file_format || "PDF")} • ${escapeHtml(d.risk_level)} ${d.risk_score}/100)</option>`
            )
            .join("");
    }

    function switchWorkspaceView(viewName) {
        const view = VIEW_TITLES[viewName] ? viewName : "overview";
        state.currentView = view;

        if (el.topbarViewTitle) {
            el.topbarViewTitle.textContent = VIEW_TITLES[view];
        }
        if (el.workspaceNav) {
            el.workspaceNav.querySelectorAll(".nav-item[data-view]").forEach((btn) => {
                btn.classList.toggle("active", btn.dataset.view === view);
            });
        }

        const isDocView = DOC_BOUND_VIEWS.has(view);
        if (el.activeDocBar) {
            el.activeDocBar.classList.toggle("hidden", !isDocView);
        }

        document.querySelectorAll(".ws-section[data-section]").forEach((sec) => {
            const match = sec.dataset.section === view;
            if (!match) {
                sec.classList.add("hidden");
            } else if (isDocView && !state.selectedDoc) {
                sec.classList.add("hidden");
            } else {
                sec.classList.remove("hidden");
            }
        });

        if (el.inspectorEmpty) {
            el.inspectorEmpty.classList.toggle("hidden", !(isDocView && !state.selectedDoc));
        }
    }

    function renderDocumentsList() {
        populateActiveDocSwitcher();
        if (!state.documents.length) {
            el.documentsList.innerHTML = `
                <div class="empty-state">
                    No matching files found. Upload a PDF, CSV, or XLSX file or clear your filters.
                </div>`;
            return;
        }

        el.documentsList.innerHTML = state.documents
            .map((doc) => {
                const isActive = doc.id === state.selectedDocId ? "active" : "";
                const fmt = doc.file_format || "PDF";
                const sizeLabel = doc.tabular_stats
                    ? `${doc.tabular_stats.row_count} row(s)`
                    : `${doc.page_count} page(s)`;
                return `
                    <article class="doc-item ${isActive}" data-doc-id="${escapeHtml(doc.id)}">
                        <div class="doc-item-top">
                            <span class="doc-filename">${escapeHtml(doc.filename)}</span>
                            <span class="badge ${riskBadgeClass(doc.risk_level)}">
                                ${escapeHtml(doc.risk_level)} (${doc.risk_score}/100)
                            </span>
                        </div>
                        <div class="doc-meta-row">
                            <span class="badge badge-format">${escapeHtml(fmt)}</span>
                            <span class="badge badge-neutral">${escapeHtml(doc.doc_type)}</span>
                            <span>${sizeLabel}</span>
                            <span>•</span>
                            <span>${formatBytes(doc.size_bytes)}</span>
                            <span>•</span>
                            <span>${escapeHtml(doc.review_status)}</span>
                        </div>
                        <div class="doc-quick-links">
                            <button type="button" class="doc-quick-btn" data-jump-view="forensics">4.2 Forensics</button>
                            <button type="button" class="doc-quick-btn" data-jump-view="data">Data &amp; CoA</button>
                            <button type="button" class="doc-quick-btn" data-jump-view="briefing">Groq Briefing</button>
                            <button type="button" class="doc-quick-btn" data-jump-view="review">Review</button>
                            <button type="button" class="doc-quick-btn doc-delete-btn" data-delete-doc-id="${escapeHtml(doc.id)}">Delete</button>
                        </div>
                    </article>
                `;
            })
            .join("");
    }

    function renderTableRows(columns, rows, meta) {
        if (!columns || !columns.length) {
            el.tablePreviewEl.innerHTML = "";
            return;
        }
        const tierColIdx = columns.indexOf("AI_Risk_Tier");
        const scoreColIdx = columns.indexOf("AI_Risk_Score");
        const headerHtml = `<thead><tr>${columns.map((c) => `<th>${escapeHtml(c)}</th>`).join("")}</tr></thead>`;
        const bodyHtml = rows.length
            ? `<tbody>${rows
                  .map(
                      (row) =>
                          `<tr>${row
                              .map((cell, cIdx) => {
                                  if (cIdx === tierColIdx && cell) {
                                      return `<td><span class="badge ${riskBadgeClass(cell)}">${escapeHtml(cell)}</span></td>`;
                                  }
                                  if (cIdx === scoreColIdx && cell !== "") {
                                      return `<td><strong class="mono">${escapeHtml(cell)}/100</strong></td>`;
                                  }
                                  return `<td>${escapeHtml(cell)}</td>`;
                              })
                              .join("")}</tr>`
                  )
                  .join("")}</tbody>`
            : `<tbody><tr><td colspan="${columns.length}" class="muted-text">No rows matched this filter or range.</td></tr></tbody>`;
        el.tablePreviewEl.innerHTML = headerHtml + bodyHtml;

        if (meta) {
            const clampedMsg = meta.clamped ? " (clamped to max 300 rows per view)" : "";
            const queryMsg = meta.query ? ` matching "${meta.query}"` : "";
            el.tableRangeNotice.textContent = meta.returned_rows
                ? `Showing rows ${meta.start_row.toLocaleString()}–${meta.end_row.toLocaleString()} of ${meta.matched_rows.toLocaleString()}${queryMsg}${clampedMsg}. Max 300 rows shown at a time.`
                : `0 rows found${queryMsg} in ${meta.total_rows.toLocaleString()} total rows.`;
            if (meta.start_row > 0) {
                el.tableStartRow.value = meta.start_row;
                el.tableEndRow.value = meta.end_row;
            }
        }
    }

    function renderTablePreview(doc) {
        const preview = doc?.table_preview;
        if (!preview || !preview.columns || !preview.columns.length) {
            el.tablePreviewWrapper.classList.add("hidden");
            el.tablePreviewEl.innerHTML = "";
            el.tableStatsLabel.textContent = "";
            el.tableRangeNotice.textContent = "";
            return;
        }

        const stats = doc.tabular_stats || {};
        const totalRows = preview.total_rows || stats.row_count || 0;
        el.tableStatsLabel.textContent =
            `${totalRows.toLocaleString()} total row(s) • ${stats.column_count || preview.columns.length} column(s)` +
            (stats.missing_cells ? ` • ${stats.missing_cells.toLocaleString()} blank cell(s)` : "");

        // Backward compatibility if older metadata lacks the "Row #" column
        let cols = preview.columns;
        let rows = preview.rows || [];
        if (cols[0] !== "Row #") {
            cols = ["Row #", ...cols];
            rows = rows.map((r, i) => [i + 1, ...r]);
        }

        el.tableSearchInput.value = "";
        el.tableStartRow.value = 1;
        el.tableEndRow.value = Math.min(100, totalRows || 100);
        renderTableRows(cols, rows.slice(0, 100), {
            start_row: rows.length ? 1 : 0,
            end_row: Math.min(100, rows.length),
            matched_rows: totalRows,
            total_rows: totalRows,
            returned_rows: Math.min(100, rows.length),
            clamped: false,
            query: "",
        });
        el.tablePreviewWrapper.classList.remove("hidden");
    }

    async function fetchTableRange(startRow, endRow, queryText) {
        if (!state.selectedDocId) return;
        let start = Math.max(1, Number(startRow) || 1);
        let end = Math.max(start, Number(endRow) || start + 99);
        let wasClamped = false;
        if (end - start + 1 > 300) {
            end = start + 299;
            wasClamped = true;
        }

        el.tableLoadRangeBtn.disabled = true;
        el.tableRangeNotice.textContent = "Loading rows from dataset...";
        try {
            const params = new URLSearchParams({
                start: String(start),
                end: String(end),
            });
            const q = (queryText || "").trim();
            if (q) params.set("q", q);

            const response = await fetch(`/api/documents/${encodeURIComponent(state.selectedDocId)}/rows?${params.toString()}`);
            const data = await response.json();
            if (!response.ok) {
                el.tableRangeNotice.textContent = data.error || "Failed to load row range.";
                return;
            }
            data.clamped = data.clamped || wasClamped;
            renderTableRows(data.columns, data.rows, data);
        } catch (err) {
            el.tableRangeNotice.textContent = `Error loading rows: ${err.message}`;
        } finally {
            el.tableLoadRangeBtn.disabled = false;
        }
    }

    async function fetchSectionRawRange(startRow, endRow) {
        if (!state.selectedDocId) return;
        let start = Math.max(1, Number(startRow) || 1);
        let end = Math.max(start, Number(endRow) || start + 99);
        let clamped = false;
        if (end - start + 1 > 300) {
            end = start + 299;
            clamped = true;
        }

        el.sectionLoadRangeBtn.disabled = true;
        el.pageStats.textContent = "Loading raw text range...";
        try {
            const params = new URLSearchParams({
                start: String(start),
                end: String(end),
            });
            const response = await fetch(`/api/documents/${encodeURIComponent(state.selectedDocId)}/rows?${params.toString()}`);
            const data = await response.json();
            if (!response.ok) {
                el.extractedTextBox.textContent = data.error || "Failed to load raw text range.";
                el.pageStats.textContent = "";
                return;
            }
            if (!data.rows || !data.rows.length) {
                el.extractedTextBox.textContent = `No rows found in range ${start}–${end} (total rows: ${(data.total_rows || 0).toLocaleString()}).`;
                el.pageStats.textContent = "0 rows";
                return;
            }

            el.sectionStartRow.value = data.start_row;
            el.sectionEndRow.value = data.end_row;
            const colHeaders = (data.columns || []).slice(1).join(" | ");
            const lines = [
                `[Raw Data | Rows ${data.start_row.toLocaleString()}–${data.end_row.toLocaleString()} of ${data.total_rows.toLocaleString()}]`,
                colHeaders,
                ...data.rows.map((r) => `Row ${r[0]}: ${r.slice(1).join(" | ")}`),
            ];
            const rawText = lines.join("\n");
            el.extractedTextBox.textContent = rawText;
            const words = rawText.trim().split(/\s+/).length;
            const clampNote = (data.clamped || clamped) ? " • clamped to max 300 rows" : "";
            el.pageStats.textContent = `${data.returned_rows} rows • ${words} words • ${rawText.length} chars${clampNote}`;
        } catch (err) {
            el.extractedTextBox.textContent = `Error loading text range: ${err.message}`;
            el.pageStats.textContent = "";
        } finally {
            el.sectionLoadRangeBtn.disabled = false;
        }
    }

    function renderSelectedPageText() {
        const doc = state.selectedDoc;
        if (!doc || !doc.pages || !doc.pages.length) {
            el.extractedTextBox.textContent = "No content sections available for this file.";
            el.pageStats.textContent = "";
            return;
        }

        const rawValue = String(el.pageSelect.value || "1");
        if (rawValue.startsWith("range:")) {
            const [, startStr, endStr] = rawValue.split(":");
            fetchSectionRawRange(Number(startStr), Number(endStr));
            return;
        }

        const pageNumber = Number(rawValue) || 1;
        const pageObj = doc.pages.find((p) => p.page === pageNumber) || doc.pages[0];
        el.pageStats.textContent = `${pageObj.word_count} words • ${pageObj.char_count} chars`;
        el.extractedTextBox.textContent =
            pageObj.text || "[No extractable text found in this section — scanned PDFs may require OCR.]";
    }

    function renderInspector(doc) {
        if (!doc) {
            el.inspectorTitle.textContent = "Document Inspector";
            el.inspectorSubtitle.textContent = "Select a file from the vault or upload a new one to inspect findings.";
            el.inspectorQuickActions.classList.add("hidden");
            switchWorkspaceView(state.currentView);
            return;
        }

        const fmt = doc.file_format || "PDF";
        el.inspectorTitle.textContent = doc.filename;
        const unitLabel = doc.tabular_stats
            ? `${doc.tabular_stats.row_count} row(s), ${doc.tabular_stats.column_count} col(s)`
            : `${doc.page_count} page(s)`;
        el.inspectorSubtitle.textContent = `${fmt} • ${doc.doc_type} • ${unitLabel} • Uploaded ${formatUtcDate(doc.uploaded_at)}`;
        el.viewOriginalPdfLink.href = `/api/documents/${encodeURIComponent(doc.id)}/file`;
        el.viewOriginalPdfLink.textContent = fmt === "PDF" ? "Open PDF" : `Download ${fmt}`;
        el.printableReportLink.href = `/api/documents/${encodeURIComponent(doc.id)}/report`;
        el.exportCsvLink.href = `/api/documents/${encodeURIComponent(doc.id)}/export`;

        el.inspectorQuickActions.classList.remove("hidden");
        switchWorkspaceView(state.currentView);

        const sig = doc.signals || {};
        el.signalsGrid.innerHTML = `
            <div class="signal-box">
                <span>Risk Score</span>
                <strong>${doc.risk_score} / 100 (${escapeHtml(doc.risk_level)})</strong>
            </div>
            <div class="signal-box">
                <span>Detected Amounts</span>
                <strong>${sig.amount_count || 0}</strong>
            </div>
            <div class="signal-box">
                <span>Total Extracted Value</span>
                <strong>${formatCurrency(sig.total_amount || 0)}</strong>
            </div>
            <div class="signal-box">
                <span>Largest Single Amount</span>
                <strong>${formatCurrency(sig.max_amount || 0)}</strong>
            </div>
            <div class="signal-box">
                <span>Detected References</span>
                <strong>${(sig.references && sig.references.length) ? escapeHtml(sig.references.slice(0, 3).join(", ")) : "None"}</strong>
            </div>
            <div class="signal-box">
                <span>Detected Dates</span>
                <strong>${(sig.dates && sig.dates.length) ? escapeHtml(sig.dates.slice(0, 2).join(", ")) : "None"}</strong>
            </div>
        `;

        const ml = doc.ml_analysis || null;
        if (ml && ml.status === "completed") {
            el.mlModelBadge.textContent = ml.model_used || "ML Model";
            el.mlSummaryStats.textContent = `Threshold: ${ml.threshold} • Scored ${Number(ml.total_scored_rows || 0).toLocaleString()} row(s)`;
            el.mlSummaryChips.innerHTML = `
                <span class="stat-chip">Flagged Rows: <strong>${Number(ml.flagged_rows_count || 0).toLocaleString()} (${ml.flagged_rate_pct ?? 0}%)</strong></span>
                <span class="stat-chip">Max Score (0–100): <strong>${ml.max_risk_score_100 ?? Math.round(ml.max_risk_score || 0)}</strong></span>
                <span class="stat-chip">Mean Score: <strong>${ml.mean_risk_score_100 ?? ml.mean_risk_score ?? 0}</strong></span>
            `;

            const tiers = ml.risk_tier_counts || null;
            if (el.mlRiskTiersBar && tiers) {
                const tHigh = Number(tiers.High || 0);
                const tMed = Number(tiers.Medium || 0);
                const tLow = Number(tiers.Low || 0);
                const tTot = Math.max(1, tHigh + tMed + tLow);
                el.mlRiskTiersBar.innerHTML = `
                    <div class="tier-stacked-track" title="Risk Tier Distribution across all scored rows">
                        <div class="tier-seg-high" style="width:${((tHigh / tTot) * 100).toFixed(1)}%"></div>
                        <div class="tier-seg-med" style="width:${((tMed / tTot) * 100).toFixed(1)}%"></div>
                        <div class="tier-seg-low" style="width:${((tLow / tTot) * 100).toFixed(1)}%"></div>
                    </div>
                    <div class="tier-legend-row">
                        <span class="badge badge-high mono">High: ${tHigh.toLocaleString()}</span>
                        <span class="badge badge-medium mono">Medium: ${tMed.toLocaleString()}</span>
                        <span class="badge badge-low mono">Low: ${tLow.toLocaleString()}</span>
                    </div>`;
                el.mlRiskTiersBar.classList.remove("hidden");
            } else if (el.mlRiskTiersBar) {
                el.mlRiskTiersBar.classList.add("hidden");
            }

            const fc = ml.forensic_checks || null;
            if (el.mlForensicMatrix && fc) {
                const items = [
                    { label: "Duplicate Inv/Pay", val: Number(fc.duplicate_invoices_or_payments || 0) },
                    { label: "Split Payments", val: Number(fc.split_payments || 0) },
                    { label: "Vendor Outliers", val: Number(fc.statistical_outliers || 0) },
                    { label: "Off-Hours / Wknd", val: Number(fc.timing_anomalies || 0) },
                    { label: "Round / Manual", val: Number(fc.round_manual_entries || 0) },
                ];
                el.mlForensicMatrix.innerHTML = items
                    .map(
                        (it) => `
                        <div class="forensic-tile ${it.val > 0 ? "hit" : ""}">
                            <span>${escapeHtml(it.label)}</span>
                            <strong>${it.val.toLocaleString()}</strong>
                        </div>`
                    )
                    .join("");
                el.mlForensicMatrix.classList.remove("hidden");
            } else if (el.mlForensicMatrix) {
                el.mlForensicMatrix.classList.add("hidden");
            }

            el.mlModelNotes.textContent = ml.notes || "";
            const topRows = ml.top_flagged_rows || [];
            if (topRows.length) {
                el.mlTopRowsTable.innerHTML = `
                    <thead>
                        <tr><th>Row #</th><th>Entity</th><th>Counterparty</th><th>Amount</th><th>Score (0–100)</th><th>Tier</th><th>ML Prob</th><th>Explainable Reasons</th></tr>
                    </thead>
                    <tbody>
                        ${topRows
                            .map((r) => {
                                const tier = r.risk_tier || (r.flagged ? "High" : "Low");
                                const score100 = r.risk_score_100 ?? Math.round(r.risk_score_pct || 0);
                                return `
                            <tr>
                                <td><button type="button" class="btn btn-ghost btn-sm jump-row-btn mono" data-jump-row="${r.row_number}">Row ${r.row_number}</button></td>
                                <td>${escapeHtml(r.entity)}</td>
                                <td>${escapeHtml(r.counterparty)}</td>
                                <td class="mono">${formatCurrency(r.amount)}</td>
                                <td class="mono"><strong>${score100}/100</strong></td>
                                <td><span class="badge ${riskBadgeClass(tier)}">${escapeHtml(tier)}</span></td>
                                <td class="mono">${r.risk_score_pct}%</td>
                                <td>${escapeHtml((r.reasons || []).join("; "))}</td>
                            </tr>`;
                            })
                            .join("")}
                    </tbody>`;
                el.mlTopRowsWrapper.classList.remove("hidden");
            } else {
                el.mlTopRowsWrapper.classList.add("hidden");
            }
            el.mlRiskCard.classList.remove("hidden");
        } else {
            el.mlRiskCard.classList.add("hidden");
        }

        const benford = doc.benford_analysis || null;
        if (benford && benford.status === "completed" && Array.isArray(benford.digits)) {
            const conf = String(benford.conformity || "");
            el.benfordConformityBadge.textContent = conf;
            el.benfordConformityBadge.className = `badge ${conf.includes("Nonconforming") ? "badge-high" : (conf.includes("Marginal") ? "badge-medium" : "badge-low")}`;
            el.benfordStatsLabel.textContent = `n=${Number(benford.sample_size || 0).toLocaleString()} • MAD=${benford.mad} • Chi2=${benford.chi_square}`;
            const maxPct = Math.max(35, ...benford.digits.map((d) => Math.max(d.observed_pct, d.expected_pct)));
            el.benfordBarsChart.innerHTML = benford.digits
                .map((d) => {
                    const obsH = Math.max(4, Math.round((d.observed_pct / maxPct) * 100));
                    const expH = Math.max(4, Math.round((d.expected_pct / maxPct) * 100));
                    return `
                        <div class="benford-col" title="Digit ${d.digit}: Observed ${d.observed_pct}% vs Benford ${d.expected_pct}%">
                            <div class="benford-track">
                                <div class="benford-bar-obs" style="height:${obsH}%"></div>
                                <div class="benford-bar-exp" style="height:${expH}%"></div>
                            </div>
                            <span class="benford-label">${d.digit}</span>
                            <span class="benford-sub">${d.observed_pct}% / ${d.expected_pct}%</span>
                        </div>`;
                })
                .join("");
            el.benfordCard.classList.remove("hidden");
        } else {
            el.benfordCard.classList.add("hidden");
        }

        const norm = doc.normalization_report || null;
        if (norm && (fmt === "CSV" || fmt === "XLSX")) {
            el.downloadNormalizedLink.href = `/api/documents/${encodeURIComponent(doc.id)}/normalized`;
            const dateCols = norm.standardized_date_columns?.length
                ? norm.standardized_date_columns.join(", ")
                : "None";
            const currCols = norm.standardized_currency_columns?.length
                ? norm.standardized_currency_columns.join(", ")
                : "None";
            el.normalizationSummary.innerHTML = `
                <span class="stat-chip">Rows: <strong>${(norm.rows_after ?? 0).toLocaleString()}</strong>${norm.empty_rows_dropped ? ` (${norm.empty_rows_dropped} empty dropped)` : ""}</span>
                <span class="stat-chip">Date Cols (YYYY-MM-DD): <strong>${escapeHtml(dateCols)}</strong></span>
                <span class="stat-chip">Currency Cols (float): <strong>${escapeHtml(currCols)}</strong></span>
                <span class="stat-chip">Placeholders Cleared: <strong>${(norm.placeholders_cleared ?? 0).toLocaleString()}</strong></span>
                <span class="stat-chip">Missing Cells: <strong>${(norm.total_missing_cells ?? 0).toLocaleString()}</strong></span>
            `;
            const issues = norm.validation_issues || [];
            el.normalizationIssuesList.innerHTML = issues.length
                ? issues.map((item) => `<li>${escapeHtml(item)}</li>`).join("")
                : `<li>All columns passed formatting &amp; missing-field validation cleanly.</li>`;
            el.normalizationCard.classList.remove("hidden");
        } else {
            el.normalizationCard.classList.add("hidden");
        }

        const coa = doc.categorization_summary || null;
        if (coa && coa.status === "completed") {
            el.coaModelBadge.textContent = coa.model_used || "coa_categorizer";
            el.coaStatsLabel.textContent = `Conf Threshold: ${coa.confidence_threshold_pct ?? 57.1}%`;
            el.coaSummaryChips.innerHTML = `
                <span class="stat-chip">Total Rows: <strong>${Number(coa.total_rows || 0).toLocaleString()}</strong></span>
                <span class="stat-chip">Auto-Categorized: <strong>${Number(coa.auto_categorized_rows || 0).toLocaleString()}</strong></span>
                <span class="stat-chip">Pre-Labeled: <strong>${Number(coa.preserved_existing_rows || 0).toLocaleString()}</strong></span>
                <span class="stat-chip">Needs Review: <strong>${Number(coa.low_confidence_rows || 0).toLocaleString()}</strong></span>
            `;
            el.coaNotes.textContent = coa.notes || "";
            const breakdown = coa.category_breakdown || [];
            if (breakdown.length) {
                el.coaBreakdownTable.innerHTML = `
                    <thead>
                        <tr><th>Chart of Accounts Category</th><th>Entries</th><th>Total Value</th></tr>
                    </thead>
                    <tbody>
                        ${breakdown
                            .map(
                                (item) => `
                            <tr>
                                <td><strong>${escapeHtml(item.category)}</strong></td>
                                <td>${Number(item.count || 0).toLocaleString()}</td>
                                <td>${formatCurrency(item.total_amount || 0)}</td>
                            </tr>`
                            )
                            .join("")}
                    </tbody>`;
                el.coaTableWrapper.classList.remove("hidden");
            } else {
                el.coaTableWrapper.classList.add("hidden");
            }
            el.coaCard.classList.remove("hidden");
        } else {
            el.coaCard.classList.add("hidden");
        }

        const ai = doc.ai_analysis || null;
        if (ai) {
            el.aiInsightModelBadge.textContent = ai.model || "openai/gpt-oss-120b";
            el.aiInsightBody.innerHTML = renderBriefingMarkdown(ai.summary || "No AI summary generated yet.");
        } else {
            el.aiInsightModelBadge.textContent = "openai/gpt-oss-120b";
            el.aiInsightBody.textContent = "Click 'Run Groq AI Audit' to generate an executive briefing for this file.";
        }

        const flags = doc.flags || [];
        el.flagsList.innerHTML = flags.length
            ? flags
                  .map(
                      (flag) => `
                <div class="flag-card">
                    <div class="flag-card-head">
                        <strong>${escapeHtml(flag.title)}</strong>
                        <span class="badge ${riskBadgeClass(flag.severity)}">${escapeHtml(flag.severity)}</span>
                    </div>
                    <p>${escapeHtml(flag.detail)}</p>
                </div>`
                  )
                  .join("")
            : `<p class="empty-muted">No flags generated for this file.</p>`;

        renderTablePreview(doc);

        const pages = doc.pages || [];
        let pageOptionsHtml = pages
            .map((p) => `<option value="${p.page}">${escapeHtml(p.label || `Page ${p.page}`)}</option>`)
            .join("");

        const totalTabularRows = doc.tabular_stats?.row_count || 0;
        if (totalTabularRows > 175) {
            const jumps = [
                { pct: "25%", start: Math.max(1, Math.floor(totalTabularRows * 0.25)) },
                { pct: "50%", start: Math.max(1, Math.floor(totalTabularRows * 0.50)) },
                { pct: "75%", start: Math.max(1, Math.floor(totalTabularRows * 0.75)) },
                { pct: "End", start: Math.max(1, totalTabularRows - 99) },
            ];
            pageOptionsHtml += jumps
                .map((j) => {
                    const end = Math.min(totalTabularRows, j.start + 99);
                    return `<option value="range:${j.start}:${end}">Jump ${j.pct} (Rows ${j.start.toLocaleString()}–${end.toLocaleString()})</option>`;
                })
                .join("");
        }

        el.pageSelect.innerHTML = pageOptionsHtml;
        if (totalTabularRows > 0) {
            el.sectionStartRow.value = 1;
            el.sectionEndRow.value = Math.min(100, totalTabularRows);
            el.sectionRangeForm.classList.remove("hidden");
        } else {
            el.sectionRangeForm.classList.add("hidden");
        }
        renderSelectedPageText();

        el.reviewStatusSelect.value = doc.review_status || "Pending Review";
        el.reviewerNotesInput.value = doc.reviewer_notes || "";
        el.reviewSaveStatus.textContent = "";

        renderReviewReadiness(doc);
        renderLineByLineReview(doc);
        updateReviewDecisionUI();
        renderAuditTrail(doc);
    }

    function updateFinalReviewLockState(doc) {
        if (!el.reviewForm || !doc) return;
        const prog = doc.review_progress || { reviewed: 0, total: 0, all_reviewed: true };
        const isLocked = !prog.all_reviewed;
        el.reviewForm.classList.toggle("locked", isLocked);
        if (el.reviewFinalLockBanner) {
            el.reviewFinalLockBanner.classList.toggle("hidden", !isLocked);
            if (isLocked) {
                const rem = Math.max(0, (prog.total || 0) - (prog.reviewed || 0));
                el.reviewFinalLockBanner.textContent = `Review all ${prog.total} AI-flagged risky line(s) in Step 1 above (${rem} remaining) to unlock overall document human review.`;
            }
        }
        if (el.reviewStatusSelect) el.reviewStatusSelect.disabled = isLocked;
        if (el.reviewerNotesInput) el.reviewerNotesInput.disabled = isLocked;
        if (el.reviewSubmitBtn) el.reviewSubmitBtn.disabled = isLocked;
        if (el.reviewResetBtn) {
            const hasOverallReview =
                (doc.review_status && doc.review_status !== "Pending Review") ||
                Boolean((doc.reviewer_notes || "").trim());
            el.reviewResetBtn.disabled = !hasOverallReview;
        }
        if (el.reviewQuickDecisions) {
            el.reviewQuickDecisions.querySelectorAll("[data-review-choice]").forEach((btn) => {
                btn.disabled = isLocked;
            });
        }
    }

    function renderLineByLineReview(doc) {
        if (!el.lineReviewList || !doc) return;
        const items = Array.isArray(doc.risky_items) ? doc.risky_items : [];
        const prog = doc.review_progress || { reviewed: 0, total: items.length, all_reviewed: items.length === 0 };
        const totalRiskyCount = doc.total_risky_items_count ?? items.length;
        const pct = prog.total > 0 ? Math.round((prog.reviewed / prog.total) * 100) : 100;

        if (el.lineReviewProgressBadge) {
            el.lineReviewProgressBadge.textContent = `${prog.reviewed} / ${prog.total} Reviewed`;
            el.lineReviewProgressBadge.classList.toggle("complete", Boolean(prog.all_reviewed));
        }
        if (el.lineReviewProgressBar) {
            el.lineReviewProgressBar.style.width = `${pct}%`;
        }
        if (el.lineReviewSubtitle) {
            if (prog.total === 0) {
                el.lineReviewSubtitle.textContent = "No AI-marked risky lines detected. Proceed directly to overall human sign-off below.";
            } else if (prog.all_reviewed) {
                el.lineReviewSubtitle.textContent = `All ${prog.total} risky line(s) reviewed. Overall human sign-off below is unlocked.`;
            } else if (totalRiskyCount > prog.total) {
                el.lineReviewSubtitle.textContent = `Showing top ${prog.total} highest-risk lines (of ${Number(totalRiskyCount).toLocaleString()} flagged). Review each line to unlock overall sign-off.`;
            } else {
                el.lineReviewSubtitle.textContent = `Review every AI-flagged risky line (${prog.total - prog.reviewed} remaining) to unlock overall sign-off.`;
            }
        }

        if (!items.length) {
            el.lineReviewList.innerHTML = `<div class="compliance-empty muted-text">No High or Medium risky lines flagged by AI on this document.</div>`;
        } else {
            const prevScroll = el.lineReviewList.scrollTop;
            el.lineReviewList.innerHTML = items
                .map((item) => {
                    const rev = item.review || null;
                    const revStatus = rev?.status || "";
                    const cardStateClass =
                        revStatus === "Verified/Approved"
                            ? "reviewed-approved"
                            : revStatus === "Needs Investigation"
                              ? "reviewed-investigate"
                              : revStatus === "Confirmed Issue"
                                ? "reviewed-issue"
                                : "";
                    const tier = item.risk_tier || "Medium";
                    const tierBadge = `<span class="badge ${riskBadgeClass(tier)}">${escapeHtml(tier)}</span>`;
                    const statusBadge = revStatus
                        ? `<span class="badge ${revStatus === "Verified/Approved" ? "badge-low" : revStatus === "Needs Investigation" ? "badge-medium" : "badge-high"}">${escapeHtml(revStatus)}</span>`
                        : `<span class="badge badge-neutral">Unreviewed</span>`;

                    let headMetaHtml = "";
                    if (item.kind === "row") {
                        const party = item.counterparty && item.counterparty !== "—" ? item.counterparty : item.entity;
                        headMetaHtml = `
                            <button type="button" class="btn btn-ghost btn-sm jump-row-btn mono" data-jump-line-row="${item.row_number}">Row ${item.row_number}</button>
                            <strong>${escapeHtml(party || "Transaction")}</strong>
                            ${item.category && item.category !== "—" ? `<span class="muted-text">(${escapeHtml(item.category)})</span>` : ""}
                            <span class="mono">${formatCurrency(item.amount || 0)}</span>
                            <span class="badge badge-neutral mono">Risk ${item.risk_score_100}/100</span>
                            ${tierBadge}
                        `;
                    } else {
                        headMetaHtml = `
                            <strong>${escapeHtml(item.title || "Flagged Finding")}</strong>
                            <span class="badge badge-neutral mono">Risk ${item.risk_score_100}/100</span>
                            ${tierBadge}
                        `;
                    }

                    const reasonsText = (item.reasons || []).join("; ");
                    return `
                        <article class="line-review-card ${cardStateClass}" data-line-card="${escapeHtml(item.item_key)}">
                            <div class="line-review-card-top">
                                <div class="line-review-meta">${headMetaHtml}</div>
                                ${statusBadge}
                            </div>
                            <div class="line-review-reasons">${escapeHtml(reasonsText)}</div>
                            <div class="line-review-controls">
                                <input type="text" class="line-note-input" data-line-note="${escapeHtml(item.item_key)}" value="${escapeHtml(rev?.notes || "")}" placeholder="Optional reviewer note for this line...">
                                <div class="line-action-btns">
                                    <button type="button" class="line-btn ${revStatus === "Verified/Approved" ? "active-approve" : ""}" data-line-key="${escapeHtml(item.item_key)}" data-line-decision="Verified/Approved">Approve</button>
                                    <button type="button" class="line-btn ${revStatus === "Needs Investigation" ? "active-investigate" : ""}" data-line-key="${escapeHtml(item.item_key)}" data-line-decision="Needs Investigation">Investigate</button>
                                    <button type="button" class="line-btn ${revStatus === "Confirmed Issue" ? "active-issue" : ""}" data-line-key="${escapeHtml(item.item_key)}" data-line-decision="Confirmed Issue">Confirm Issue</button>
                                </div>
                            </div>
                        </article>`;
                })
                .join("");
            el.lineReviewList.scrollTop = prevScroll;
        }

        // Auto-suggest overall decision once all risky lines have been reviewed and status is still Pending
        if (prog.all_reviewed && items.length > 0 && (doc.review_status || "Pending Review") === "Pending Review") {
            const statuses = items.map((it) => it.review?.status).filter(Boolean);
            if (statuses.includes("Confirmed Issue")) {
                el.reviewStatusSelect.value = "Confirmed Issue";
            } else if (statuses.includes("Needs Investigation")) {
                el.reviewStatusSelect.value = "Needs Investigation";
            } else if (statuses.length === items.length) {
                el.reviewStatusSelect.value = "Verified/Approved";
            }
        }

        updateFinalReviewLockState(doc);
    }

    async function submitLineItemReview(itemKey, decision, noteValue) {
        if (!state.selectedDocId || !itemKey || !decision) return;
        const response = await fetch(`/api/documents/${encodeURIComponent(state.selectedDocId)}/item-review`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                item_key: itemKey,
                review_status: decision,
                reviewer_notes: noteValue,
            }),
        });
        const data = await response.json();
        if (!response.ok) {
            if (el.reviewSaveStatus) {
                el.reviewSaveStatus.textContent = data.error || "Failed to save line review.";
            }
            return;
        }
        state.selectedDoc = data.document;
        if (data.summary) {
            renderSummary(data.summary);
        }
        renderReviewReadiness(data.document);
        renderLineByLineReview(data.document);
        updateReviewDecisionUI();
        renderAuditTrail(data.document);
    }

    function computeDocRisk(doc, statusOverride = null) {
        if (!doc) return 0;
        const status = statusOverride || doc.review_status || "Pending Review";
        if (status === "Verified/Approved") return 0;
        if (status === "Confirmed Issue") return 100;
        return Math.max(0, Math.min(100, Math.round(Number(doc.risk_score ?? 0))));
    }

    function computeProjectedVaultRisk(doc, statusOverride) {
        const docsList = state.allDocuments.length ? state.allDocuments : state.documents;
        if (!docsList.length) {
            return Number(state.lastSummary?.audit_risk_score ?? computeDocRisk(doc, statusOverride));
        }
        let riskSum = 0;
        for (const item of docsList) {
            const st = item.id === doc?.id ? statusOverride : item.review_status;
            riskSum += computeDocRisk(item, st);
        }
        return Math.max(0, Math.min(100, Math.round(riskSum / docsList.length)));
    }

    function renderReviewReadiness(doc) {
        if (!doc || !el.reviewDocReadinessValue) return;
        const docRisk = computeDocRisk(doc);
        const vaultRisk = Math.max(
            0,
            Math.min(100, Number(state.lastSummary?.audit_risk_score ?? docRisk))
        );
        const rawRiskScore = Math.round(Number(doc.risk_score ?? 0));
        const status = doc.review_status || "Pending Review";

        el.reviewDocReadinessValue.textContent = String(docRisk);
        if (el.reviewReadinessCard) {
            el.reviewReadinessCard.classList.toggle("risk-alert", docRisk > 0);
            el.reviewReadinessCard.classList.toggle("risk-clear", docRisk === 0);
        }
        if (el.reviewReadinessCircle) {
            const circumference = 163.36;
            const offset = circumference * (1 - docRisk / 100);
            el.reviewReadinessCircle.style.strokeDashoffset = offset.toFixed(2);
            el.reviewReadinessCircle.style.stroke = docRisk > 0 ? "#f43f5e" : "#10b981";
        }
        if (el.reviewVaultReadinessChip) {
            el.reviewVaultReadinessChip.innerHTML = `Vault Risk Index: <strong>${vaultRisk}/100</strong>`;
        }

        const ml = doc.ml_analysis;
        const flagsCount = (doc.flags || []).length;
        const detectedRiskCount =
            ml && ml.status === "completed"
                ? Number(ml.flagged_rows_count || 0)
                : flagsCount;

        let verdict = "Risks Detected — Review Required";
        let guidance = "Review flagged signals below and record your sign-off decision.";
        if (status === "Verified/Approved") {
            verdict = "Verified & Approved — 100% Cleared";
            guidance = "Human reviewer approved this file. Unresolved risk score cleared to 0/100.";
        } else if (status === "Confirmed Issue") {
            verdict = "Confirmed Issue — Maximum Risk (100/100)";
            guidance = "Human review confirmed this document has critical issues (Risk Score set to 100/100).";
        } else if (status === "Needs Investigation") {
            verdict = `Needs Investigation — ${docRisk}/100 Risk`;
            guidance = `Escalated with ${detectedRiskCount.toLocaleString()} detected risk(s). Approve to clear to 0/100 or confirm issue (100/100).`;
        } else if (docRisk === 0) {
            verdict = "No Risks Detected (0/100)";
            guidance = "Automated checks found 0 risks. Select Verified/Approved to finalize human sign-off.";
        } else if (docRisk >= 50) {
            verdict = `High AI Risk Score (${docRisk}/100)`;
            guidance = `${detectedRiskCount.toLocaleString()} risk signal(s) detected. Confirm Verified/Approved to clear to 0/100, or mark Confirmed Issue (100/100).`;
        } else {
            verdict = `Moderate AI Risk Score (${docRisk}/100)`;
            guidance = `${detectedRiskCount.toLocaleString()} risk signal(s) detected. Verify findings to clear to 0/100 or escalate for investigation.`;
        }

        if (el.reviewReadinessVerdict) el.reviewReadinessVerdict.textContent = verdict;
        if (el.reviewReadinessGuidance) el.reviewReadinessGuidance.textContent = guidance;

        if (el.reviewAiDrivers) {
            const drivers = [
                `<span class="stat-chip">Detected Risks: <strong>${detectedRiskCount.toLocaleString()}</strong></span>`,
                `<span class="stat-chip">Raw AI Risk: <strong>${rawRiskScore}/100 (${escapeHtml(doc.risk_level || "Low")})</strong></span>`,
                `<span class="stat-chip">Current Status: <strong>${escapeHtml(status)}</strong></span>`,
            ];
            if (ml && ml.status === "completed") {
                drivers.push(
                    `<span class="stat-chip">ML Flagged Rows: <strong>${Number(ml.flagged_rows_count || 0).toLocaleString()} / ${Number(ml.total_scored_rows || 0).toLocaleString()}</strong></span>`
                );
                const fc = ml.forensic_checks || {};
                const forensicHits = [
                    fc.split_payments ? `Split: ${fc.split_payments}` : "",
                    fc.duplicate_invoices_or_payments ? `Dup: ${fc.duplicate_invoices_or_payments}` : "",
                    fc.statistical_outliers ? `Outliers: ${fc.statistical_outliers}` : "",
                ].filter(Boolean);
                if (forensicHits.length) {
                    drivers.push(`<span class="stat-chip">Forensics: <strong>${escapeHtml(forensicHits.join(" • "))}</strong></span>`);
                }
            }
            el.reviewAiDrivers.innerHTML = drivers.join("");
        }
    }

    function updateReviewDecisionUI() {
        const doc = state.selectedDoc;
        const chosenStatus = el.reviewStatusSelect?.value || "Pending Review";

        if (el.reviewQuickDecisions) {
            el.reviewQuickDecisions.querySelectorAll("[data-review-choice]").forEach((btn) => {
                btn.classList.toggle("active", btn.dataset.reviewChoice === chosenStatus);
            });
        }

        if (!el.reviewImpactPreview || !doc) return;
        const curDoc = computeDocRisk(doc);
        const projDoc = computeDocRisk(doc, chosenStatus);
        const curVault = Math.max(0, Math.min(100, Number(state.lastSummary?.audit_risk_score ?? curDoc)));
        const projVault = computeProjectedVaultRisk(doc, chosenStatus);
        const vaultPart = projVault !== curVault ? ` • Vault ${curVault}→${projVault}` : "";

        el.reviewImpactPreview.classList.remove("impact-positive", "impact-warn", "impact-danger");
        if (chosenStatus === "Verified/Approved") {
            el.reviewImpactPreview.textContent =
                curDoc > 0
                    ? `Clears Risk: ${curDoc} → 0/100 (100% Approved)${vaultPart}`
                    : `Verified Approved • Risk: 0/100${vaultPart}`;
            el.reviewImpactPreview.classList.add("impact-positive");
        } else if (chosenStatus === "Confirmed Issue") {
            el.reviewImpactPreview.textContent = `Confirmed Issue • Risk Score → 100/100${vaultPart}`;
            el.reviewImpactPreview.classList.add("impact-danger");
        } else if (chosenStatus === "Needs Investigation") {
            el.reviewImpactPreview.textContent = `Escalated • Risk held at ${projDoc}/100${vaultPart}`;
            el.reviewImpactPreview.classList.add("impact-warn");
        } else {
            el.reviewImpactPreview.textContent = `Pending • Risk Score: ${projDoc}/100${vaultPart}`;
        }
    }

    function classifyAuditTrailEntry(entry) {
        const action = String(entry?.action || "");
        const lower = action.toLowerCase();
        if (lower.startsWith("status set to")) {
            return { tag: "HUMAN", tone: "tone-human" };
        }
        if (lower.includes("groq") || lower.includes("ai audit")) {
            return { tag: "AI", tone: "tone-ai" };
        }
        if (lower.includes("ml risk") || lower.includes("categorization")) {
            return { tag: "ML", tone: "tone-ml" };
        }
        return { tag: "SYSTEM", tone: "tone-system" };
    }

    function formatCompactTimestamp(isoValue) {
        if (!isoValue) return "—";
        const d = new Date(isoValue);
        if (Number.isNaN(d.getTime())) return String(isoValue);
        const mo = d.toLocaleString("en-US", { month: "short", timeZone: "UTC" });
        const day = d.getUTCDate();
        const hh = String(d.getUTCHours()).padStart(2, "0");
        const mm = String(d.getUTCMinutes()).padStart(2, "0");
        return `${mo} ${day}, ${hh}:${mm} UTC`;
    }

    function renderAuditTrail(doc) {
        if (!el.auditTrailList) return;
        const trail = doc?.audit_trail || [];
        if (el.auditTrailCount) {
            el.auditTrailCount.textContent = String(trail.length);
        }

        const COLLAPSE_LIMIT = 5;
        const hasOverflow = trail.length > COLLAPSE_LIMIT;
        const visibleEntries = hasOverflow && !state.auditTrailExpanded ? trail.slice(0, COLLAPSE_LIMIT) : trail;

        if (el.auditTrailToggleBtn) {
            if (hasOverflow) {
                el.auditTrailToggleBtn.classList.remove("hidden");
                el.auditTrailToggleBtn.textContent = state.auditTrailExpanded
                    ? `Show recent (${COLLAPSE_LIMIT})`
                    : `Show all (${trail.length})`;
            } else {
                el.auditTrailToggleBtn.classList.add("hidden");
            }
        }

        if (!visibleEntries.length) {
            el.auditTrailList.innerHTML = `<li class="audit-item tone-system"><div class="audit-item-detail">No audit trail events recorded yet.</div></li>`;
            return;
        }

        el.auditTrailList.innerHTML = visibleEntries
            .map((entry) => {
                const { tag, tone } = classifyAuditTrailEntry(entry);
                const fullDetail = String(entry.detail || "");
                return `
                    <li class="audit-item ${tone}" title="${escapeHtml(fullDetail)}">
                        <div class="audit-item-top">
                            <span class="audit-item-title">
                                <span class="audit-tag ${tone} mono">${tag}</span>
                                <span class="audit-item-action">${escapeHtml(entry.action || "")}</span>
                            </span>
                            <span class="audit-time">${escapeHtml(formatCompactTimestamp(entry.timestamp))}</span>
                        </div>
                        <div class="audit-item-detail">${escapeHtml(fullDetail)}</div>
                    </li>`;
            })
            .join("");
    }

    function populateReconcileSelectors() {
        if (!el.reconBankSelect || !el.reconLedgerSelect) return;
        const tabularDocs = state.documents.filter((d) => {
            const fmt = (d.file_format || "PDF").toUpperCase();
            return fmt === "CSV" || fmt === "XLSX";
        });
        if (!tabularDocs.length) {
            const emptyOpt = `<option value="">Upload CSV or XLSX files first</option>`;
            el.reconBankSelect.innerHTML = emptyOpt;
            el.reconLedgerSelect.innerHTML = emptyOpt;
            el.reconcileBtn.disabled = true;
            return;
        }
        el.reconcileBtn.disabled = false;
        const prevBank = el.reconBankSelect.value;
        const prevLedger = el.reconLedgerSelect.value;
        const optionsHtml = tabularDocs
            .map((d) => `<option value="${escapeHtml(d.id)}">${escapeHtml(d.filename)} (${escapeHtml(d.doc_type)} • ${escapeHtml(d.file_format || "CSV")})</option>`)
            .join("");
        el.reconBankSelect.innerHTML = optionsHtml;
        el.reconLedgerSelect.innerHTML = optionsHtml;

        if (prevBank && tabularDocs.some((d) => d.id === prevBank)) {
            el.reconBankSelect.value = prevBank;
        } else {
            const preferredBank = tabularDocs.find((d) => (d.doc_type || "").includes("Bank") || d.filename.toLowerCase().includes("bank"));
            if (preferredBank) el.reconBankSelect.value = preferredBank.id;
        }
        if (prevLedger && tabularDocs.some((d) => d.id === prevLedger)) {
            el.reconLedgerSelect.value = prevLedger;
        } else {
            const preferredLedger = tabularDocs.find((d) => (d.doc_type || "").includes("Ledger") || d.filename.toLowerCase().includes("ledger"));
            if (preferredLedger) el.reconLedgerSelect.value = preferredLedger.id;
        }
    }

    async function fetchDocuments(autoSelectFirst = false) {
        if (state.fetchAbort) {
            state.fetchAbort.abort();
        }
        state.fetchAbort = new AbortController();

        const params = new URLSearchParams();
        const q = el.searchInput.value.trim();
        const fileFormat = el.filterFormat.value;
        const docType = el.filterDocType.value;
        const risk = el.filterRiskLevel.value;

        if (q) params.set("q", q);
        if (fileFormat) params.set("file_format", fileFormat);
        if (docType) params.set("doc_type", docType);
        if (risk) params.set("risk_level", risk);

        let response;
        try {
            response = await fetch(`/api/documents?${params.toString()}`, { signal: state.fetchAbort.signal });
        } catch (err) {
            if (err.name === "AbortError") return;
            throw err;
        }
        if (response.status === 401) {
            window.location.href = "/login?next=/dashboard";
            return;
        }
        const data = await response.json();
        state.documents = data.documents || [];
        const hasVaultFilters = Boolean(q || fileFormat || docType || risk);
        if (!hasVaultFilters) {
            state.allDocuments = state.documents;
        } else {
            try {
                const allResp = await fetch("/api/documents");
                if (allResp.ok) {
                    const allData = await allResp.json();
                    state.allDocuments = allData.documents || state.documents;
                }
            } catch (_) {
                if (!state.allDocuments.length) {
                    state.allDocuments = state.documents;
                }
            }
        }
        renderSummary(data.summary);
        renderDocumentsList();
        populateReconcileSelectors();
        renderQaFileSelector();
        renderComplianceLedgerSelector();

        if (state.selectedDocId && state.documents.some((d) => d.id === state.selectedDocId)) {
            await selectDocument(state.selectedDocId);
        } else if (autoSelectFirst && state.documents.length) {
            await selectDocument(state.documents[0].id);
        } else if (!state.documents.some((d) => d.id === state.selectedDocId)) {
            state.selectedDocId = null;
            state.selectedDoc = null;
            renderInspector(null);
        }
    }

    async function selectDocument(docId) {
        if (state.selectedDocId !== docId) {
            state.auditTrailExpanded = false;
        }
        state.selectedDocId = docId;
        renderDocumentsList();
        const response = await fetch(`/api/documents/${encodeURIComponent(docId)}`);
        if (!response.ok) return;
        const data = await response.json();
        state.selectedDoc = data.document;
        renderInspector(state.selectedDoc);
    }

    async function postJson(url, body) {
        const response = await fetch(url, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
        });
        return { response, data: await response.json() };
    }

    // Send the file straight to storage when the server offers it; otherwise post it to the app.
    async function uploadFile(file, docType) {
        const signed = await postJson("/api/uploads/sign", { filename: file.name, size: file.size });
        if (!signed.response.ok) return signed;

        if (signed.data.direct) {
            const stored = await fetch(signed.data.upload_url, {
                method: "PUT",
                headers: { "Content-Type": file.type || "application/octet-stream" },
                body: file,
            });
            if (!stored.ok) throw new Error(`Storage upload failed (${stored.status})`);
            return postJson("/api/uploads/complete", { path: signed.data.path, doc_type: docType });
        }

        if (file.size > signed.data.max_bytes) {
            const limit = Math.round(signed.data.max_bytes / (1024 * 1024));
            return { response: { ok: false }, data: { error: `Exceeds the ${limit} MB limit` } };
        }
        const formData = new FormData();
        formData.append("file", file);
        formData.append("doc_type", docType);
        const response = await fetch("/api/upload", { method: "POST", body: formData });
        return { response, data: await response.json() };
    }

    async function handleUploadSubmit(event) {
        event.preventDefault();
        if (!state.selectedFiles.length) {
            showBanner("error", "Please select at least one PDF, CSV, or XLSX file before uploading.");
            return;
        }

        const filesToUpload = [...state.selectedFiles];
        el.uploadSubmitBtn.disabled = true;
        el.uploadSubmitBtn.textContent = "Uploading & Analyzing...";

        let successCount = 0;
        let lastUploadedDoc = null;
        const errors = [];

        try {
            for (let i = 0; i < filesToUpload.length; i += 1) {
                const file = filesToUpload[i];
                showBanner(
                    "info",
                    `Uploading (${i + 1}/${filesToUpload.length}) "${file.name}" and running audit analysis...`
                );

                const docType = filesToUpload.length > 1
                    ? (inferDocTypeFromFilename(file.name) || el.docTypeSelect.value)
                    : el.docTypeSelect.value;
                const { response, data } = await uploadFile(file, docType);

                if (!response.ok) {
                    errors.push(`${file.name}: ${data.error || "Upload failed"}`);
                } else {
                    successCount += 1;
                    lastUploadedDoc = data.document;
                }
            }

            if (errors.length && successCount === 0) {
                showBanner("error", errors.join(" | "));
                el.uploadSubmitBtn.disabled = false;
                el.uploadSubmitBtn.textContent = "Analyze & Upload";
                return;
            }

            if (errors.length) {
                showBanner("info", `Uploaded ${successCount} file(s). Errors: ${errors.join(" | ")}`);
            } else {
                showBanner(
                    "success",
                    successCount === 1
                        ? `Successfully uploaded and analyzed "${lastUploadedDoc.filename}".`
                        : `Successfully uploaded and analyzed ${successCount} files.`
                );
            }

            setSelectedFiles([]);
            if (lastUploadedDoc) {
                state.selectedDocId = lastUploadedDoc.id;
                state.selectedDoc = lastUploadedDoc;
            }
            await fetchDocuments(false);
            if (lastUploadedDoc) {
                renderInspector(lastUploadedDoc);
            }
        } catch (err) {
            showBanner("error", `Upload error: ${err.message}`);
            el.uploadSubmitBtn.disabled = false;
            el.uploadSubmitBtn.textContent = "Analyze & Upload";
        }
    }

    async function handleRunAiAudit() {
        if (!state.selectedDocId) return;
        el.runAiAuditBtn.disabled = true;
        el.runAiAuditBtn.textContent = "Analyzing...";
        el.aiInsightBody.textContent = "Running Groq (openai/gpt-oss-120b) audit analysis...";

        try {
            const response = await fetch(`/api/documents/${encodeURIComponent(state.selectedDocId)}/ai-audit`, {
                method: "POST",
            });
            const data = await response.json();
            if (!response.ok) {
                el.aiInsightBody.textContent = data.error || "Failed to run Groq AI audit.";
                return;
            }
            state.selectedDoc = data.document;
            renderInspector(data.document);
        } catch (err) {
            el.aiInsightBody.textContent = `Error: ${err.message}`;
        } finally {
            el.runAiAuditBtn.disabled = false;
            el.runAiAuditBtn.textContent = "Run Groq AI Audit";
        }
    }

    async function handleReviewSubmit(event) {
        event.preventDefault();
        if (!state.selectedDocId) return;

        el.reviewSaveStatus.textContent = "Saving...";
        try {
            const response = await fetch(`/api/documents/${encodeURIComponent(state.selectedDocId)}/review`, {
                method: "PATCH",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    review_status: el.reviewStatusSelect.value,
                    reviewer_notes: el.reviewerNotesInput.value,
                    require_line_reviews: true,
                }),
            });
            const data = await response.json();
            if (!response.ok) {
                el.reviewSaveStatus.textContent = data.error || "Failed to save.";
                return;
            }
            state.selectedDoc = data.document;
            if (data.summary) {
                renderSummary(data.summary);
            }
            await fetchDocuments(false);
            renderInspector(data.document);
            el.reviewSaveStatus.textContent = "Saved to audit trail.";
        } catch (err) {
            el.reviewSaveStatus.textContent = `Error: ${err.message}`;
        }
    }

    async function handleReviewReset() {
        if (!state.selectedDocId) return;
        if (el.reviewResetBtn) el.reviewResetBtn.disabled = true;
        el.reviewSaveStatus.textContent = "Resetting overall review...";
        try {
            const response = await fetch(`/api/documents/${encodeURIComponent(state.selectedDocId)}/review/reset`, {
                method: "POST",
            });
            const data = await response.json();
            if (!response.ok) {
                el.reviewSaveStatus.textContent = data.error || "Failed to reset review.";
                return;
            }
            state.selectedDoc = data.document;
            if (data.summary) {
                renderSummary(data.summary);
            }
            await fetchDocuments(false);
            renderInspector(data.document);
            el.reviewSaveStatus.textContent = "Overall review reset to Pending Review.";
        } catch (err) {
            el.reviewSaveStatus.textContent = `Error: ${err.message}`;
        }
    }

    async function deleteDocumentById(docId, filename) {
        if (!docId) return;
        const label = filename ? `"${filename}"` : "this file";
        const confirmed = window.confirm(`Delete ${label} from the audit vault?`);
        if (!confirmed) return;

        const response = await fetch(`/api/documents/${encodeURIComponent(docId)}`, {
            method: "DELETE",
        });
        if (response.ok) {
            if (state.selectedDocId === docId) {
                state.selectedDocId = null;
                state.selectedDoc = null;
                renderInspector(null);
            }
            await fetchDocuments(true);
        }
    }

    async function handleDeleteSelected() {
        if (!state.selectedDocId || !state.selectedDoc) return;
        await deleteDocumentById(state.selectedDocId, state.selectedDoc.filename);
    }

    function renderCitationSnippet(rawSnippet) {
        let text = String(rawSnippet || "").trim();
        let contextTag = "";
        const bracketMatch = text.match(/^\[([^\]]+)\]\s*(.*)$/s);
        if (bracketMatch) {
            contextTag = bracketMatch[1].trim();
            text = bracketMatch[2].trim();
        }

        const headerHtml = contextTag
            ? `<div class="cite-context-tag mono">${escapeHtml(contextTag)}</div>`
            : "";

        if (text.includes("|") || text.includes("\n")) {
            const cleaned = text.replace(/\.\.\.$/, "").trim();
            const rawLines = cleaned.split(/\r?\n/).map((ln) => ln.trim()).filter(Boolean);
            const sublines = [];
            const pills = [];

            for (const ln of rawLines) {
                if (!ln.includes("|")) {
                    sublines.push(ln);
                    continue;
                }
                const segs = ln.split("|").map((s) => s.trim()).filter(Boolean);
                for (const seg of segs) {
                    const rowLead = seg.match(/^(?:Requested Row Details[^:]*:\s*)?-\s*(Row\s+\d+):\s*(.+)$/i);
                    const cleanSeg = rowLead ? rowLead[2].trim() : seg;
                    if (rowLead) {
                        pills.push(`<span class="cite-kv-pill"><strong>${escapeHtml(rowLead[1])}</strong></span>`);
                    }
                    const eqMatch = cleanSeg.match(/^([^=:]{1,34})\s*[=:]\s*(.+)$/);
                    if (eqMatch) {
                        pills.push(`<span class="cite-kv-pill"><strong>${escapeHtml(eqMatch[1].trim())}:</strong> <span class="mono">${escapeHtml(eqMatch[2].trim())}</span></span>`);
                    } else if (cleanSeg) {
                        pills.push(`<span class="cite-kv-pill">${escapeHtml(cleanSeg)}</span>`);
                    }
                }
            }

            const subHtml = sublines.length
                ? sublines.slice(0, 2).map((s) => `<div class="cite-subline">${escapeHtml(s)}</div>`).join("")
                : "";
            const pillsHtml = pills.length
                ? `<div class="cite-kv-row">${pills.slice(0, 10).join("")}</div>`
                : "";
            return `${headerHtml}${subHtml}${pillsHtml}`;
        }

        return `${headerHtml}<p class="cite-snippet-text">${escapeHtml(text)}</p>`;
    }

    function renderQaCitations(citations) {
        if (!Array.isArray(citations) || !citations.length) return "";
        const seen = new Set();
        const unique = [];
        for (const c of citations) {
            const sig = `${c.filename || ""}|${c.label || c.page || ""}|${(c.snippet || "").slice(0, 90)}`;
            if (seen.has(sig)) continue;
            seen.add(sig);
            unique.push(c);
        }

        const cardsHtml = unique
            .map((c, idx) => {
                const sectionLabel = c.label || `Page ${c.page}`;
                const fmt = c.file_format || "PDF";
                return `
                    <article class="citation-card">
                        <div class="cite-card-top">
                            <div class="cite-title-wrap">
                                <span class="cite-num mono">[${idx + 1}]</span>
                                <div class="cite-meta-stack">
                                    <strong class="cite-filename">${escapeHtml(c.filename)}</strong>
                                    <div class="cite-badges">
                                        <span class="cite-section-pill">${escapeHtml(sectionLabel)}</span>
                                        <span class="badge badge-format">${escapeHtml(fmt)}</span>
                                        <span class="badge badge-neutral">${escapeHtml(c.doc_type || "Document")}</span>
                                        ${typeof c.vector_score === "number" && c.vector_score > 0
                                            ? `<span class="badge badge-vector mono">Vector ${c.vector_score}%</span>`
                                            : ""}
                                    </div>
                                </div>
                            </div>
                            ${c.doc_id
                                ? `<button type="button" class="cite-open-btn" data-open-doc="${escapeHtml(c.doc_id)}">Inspect →</button>`
                                : ""}
                        </div>
                        <div class="cite-card-body">
                            ${renderCitationSnippet(c.snippet)}
                        </div>
                    </article>`;
            })
            .join("");

        return `
            <div class="cite-header-bar">
                <span class="cite-heading mono">GROUNDED EVIDENCE SOURCES</span>
                <span class="badge badge-neutral mono">${unique.length} source${unique.length === 1 ? "" : "s"}</span>
            </div>
            <div class="citations-grid">${cardsHtml}</div>`;
    }

    function isTabularLedgerDoc(doc) {
        const fmt = (doc?.file_format || "PDF").toUpperCase();
        return fmt === "CSV" || fmt === "XLSX";
    }

    function isPolicyDocHint(doc) {
        const dtype = (doc?.doc_type || "").trim().toLowerCase();
        const fname = (doc?.filename || "").trim().toLowerCase();
        if (dtype === "expense policy") return true;
        return /(policy|compliance|guideline|handbook|gaap|sox|irs)/.test(fname);
    }

    function formatFileBadgeClass(fmt) {
        const up = String(fmt || "PDF").toUpperCase();
        if (up === "CSV") return "fmt-csv";
        if (up === "XLSX") return "fmt-xlsx";
        return "fmt-pdf";
    }

    function setPickerOpen(btnEl, menuEl, isOpen) {
        if (!btnEl || !menuEl) return;
        menuEl.classList.toggle("hidden", !isOpen);
        btnEl.setAttribute("aria-expanded", isOpen ? "true" : "false");
    }

    function closeAllMultiPickers(exceptMenuEl = null) {
        if (el.qaDropdownMenu && el.qaDropdownMenu !== exceptMenuEl) {
            setPickerOpen(el.qaDropdownBtn, el.qaDropdownMenu, false);
        }
        if (el.complianceDropdownMenu && el.complianceDropdownMenu !== exceptMenuEl) {
            setPickerOpen(el.complianceDropdownBtn, el.complianceDropdownMenu, false);
        }
    }

    function renderMultiPickerItem(doc, isSelected, disabled = false, metaLabel = "", titleAttr = "") {
        const fmt = (doc.file_format || "PDF").toUpperCase();
        const fmtClass = formatFileBadgeClass(fmt);
        const typeText = metaLabel || doc.doc_type || "Document";
        return `
            <button
                type="button"
                class="multi-dropdown-item ${isSelected ? "selected" : ""} ${disabled ? "non-ledger" : ""}"
                ${disabled ? "disabled" : `data-picker-doc-id="${escapeHtml(doc.id)}"`}
                role="option"
                aria-selected="${isSelected ? "true" : "false"}"
                title="${escapeHtml(titleAttr || doc.filename)}"
            >
                <span class="multi-item-left">
                    <span class="multi-check-box" aria-hidden="true">${disabled ? "&ndash;" : (isSelected ? "&#10003;" : "")}</span>
                    <span class="multi-item-name">${escapeHtml(doc.filename)}</span>
                </span>
                <span class="multi-item-meta mono">
                    <span class="multi-type-tag">${escapeHtml(typeText)}</span>
                    <span class="multi-fmt-pill ${fmtClass}">${escapeHtml(fmt)}</span>
                </span>
            </button>
        `;
    }

    function renderSelectedChips(containerEl, selectedDocs, nounHint) {
        if (!containerEl) return;
        if (!selectedDocs.length) {
            containerEl.innerHTML = `<span class="muted-text multi-empty-selection">${nounHint}</span>`;
            return;
        }
        containerEl.innerHTML = selectedDocs
            .map(
                (d) => `
                    <span class="multi-file-chip mono">
                        <span>${escapeHtml(d.filename)}</span>
                        <button type="button" class="multi-chip-remove" data-remove-picker-doc="${escapeHtml(d.id)}" aria-label="Remove ${escapeHtml(d.filename)}">&times;</button>
                    </span>
                `
            )
            .join("");
    }

    function updateQaButtonLabels() {
        const count = state.qaSelectedDocIds.length;
        if (el.qaSubmitBtn && !el.qaSubmitBtn.disabled) {
            el.qaSubmitBtn.textContent = count > 0 ? `Ask Selected (${count})` : "Ask Selected";
        }
        if (el.qaAskAllBtn && !el.qaAskAllBtn.disabled) {
            el.qaAskAllBtn.textContent = "Ask All Files";
        }
    }

    function renderQaFileSelector() {
        if (!el.qaDropdownList || !el.qaSelectedChips || !el.qaDropdownLabel) return;
        const allDocs = state.allDocuments.length ? state.allDocuments : state.documents;
        const validIds = new Set(allDocs.map((d) => d.id));
        state.qaSelectedDocIds = state.qaSelectedDocIds.filter((id) => validIds.has(id));

        const selectedSet = new Set(state.qaSelectedDocIds);
        const selectedDocs = allDocs.filter((d) => selectedSet.has(d.id));
        const count = selectedDocs.length;

        el.qaDropdownLabel.textContent =
            count === 0 ? "Select Files" : (count === 1 ? selectedDocs[0].filename : `${count} Files Selected`);
        if (el.qaDropdownCount) el.qaDropdownCount.textContent = String(count);
        if (el.qaDropdownFooterCount) {
            el.qaDropdownFooterCount.textContent = `${count} ${count === 1 ? "file" : "files"} selected`;
        }
        updateQaButtonLabels();

        if (!allDocs.length) {
            el.qaDropdownList.innerHTML = `<div class="compliance-empty muted-text">No files uploaded yet. Upload files in Overview first.</div>`;
        } else {
            const prevScroll = el.qaDropdownList.scrollTop;
            const ledgerDocs = allDocs.filter(isTabularLedgerDoc);
            const pdfDocs = allDocs.filter((d) => !isTabularLedgerDoc(d));
            const parts = [];
            if (ledgerDocs.length) {
                parts.push(`<div class="multi-dropdown-section-label mono">Ledgers &amp; Tabular Files (${ledgerDocs.length})</div>`);
                for (const d of ledgerDocs) {
                    parts.push(renderMultiPickerItem(d, selectedSet.has(d.id)));
                }
            }
            if (pdfDocs.length) {
                parts.push(`<div class="multi-dropdown-section-label mono">PDFs, Invoices &amp; Policies (${pdfDocs.length})</div>`);
                for (const d of pdfDocs) {
                    parts.push(renderMultiPickerItem(d, selectedSet.has(d.id)));
                }
            }
            el.qaDropdownList.innerHTML = parts.join("");
            el.qaDropdownList.scrollTop = prevScroll;
        }

        renderSelectedChips(
            el.qaSelectedChips,
            selectedDocs,
            `Click files in the dropdown to add them, or use &ldquo;Ask All Files&rdquo;.`
        );
    }

    async function runQaQuery(mode = "selected") {
        const question = el.qaQuestionInput.value.trim();
        if (!question) return;
        setPickerOpen(el.qaDropdownBtn, el.qaDropdownMenu, false);

        const isAll = mode === "all";
        const selectedIds = isAll ? [] : [...state.qaSelectedDocIds];

        if (!isAll && !selectedIds.length) {
            el.qaResponseBox.classList.remove("hidden");
            el.qaPoweredBy.textContent = "Notice";
            el.qaAnswerText.textContent = "Click files in the dropdown to add them first, or click 'Ask All Files'.";
            el.qaCitations.innerHTML = "";
            return;
        }

        el.qaSubmitBtn.disabled = true;
        if (el.qaAskAllBtn) el.qaAskAllBtn.disabled = true;
        if (isAll && el.qaAskAllBtn) {
            el.qaAskAllBtn.textContent = "Analyzing All...";
        } else {
            el.qaSubmitBtn.textContent = "Analyzing...";
        }
        el.qaResponseBox.classList.remove("hidden");
        el.qaPoweredBy.textContent = "Querying...";
        el.qaAnswerText.textContent = "Searching uploaded documents and generating grounded audit response...";
        el.qaCitations.innerHTML = "";

        try {
            const payload = isAll ? { question, scope: "all" } : { question, doc_ids: selectedIds };
            const response = await fetch("/api/audit-query", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });
            const data = await response.json();

            if (!response.ok) {
                el.qaPoweredBy.textContent = "Error";
                el.qaAnswerText.textContent = data.error || "Unable to complete audit query.";
                return;
            }

            el.qaPoweredBy.textContent = data.powered_by || "AuditAI";
            el.qaAnswerText.innerHTML = renderBriefingMarkdown(data.answer || "");
            const citations = data.citations || [];
            el.qaCitations.innerHTML = renderQaCitations(citations);
        } catch (err) {
            el.qaPoweredBy.textContent = "Error";
            el.qaAnswerText.textContent = `Query failed: ${err.message}`;
        } finally {
            el.qaSubmitBtn.disabled = false;
            if (el.qaAskAllBtn) el.qaAskAllBtn.disabled = false;
            updateQaButtonLabels();
        }
    }

    function handleQaSubmit(event) {
        event.preventDefault();
        runQaQuery("selected");
    }

    function updateComplianceButtonLabels() {
        const count = state.complianceSelectedDocIds.length;
        if (el.runComplianceBtn && !el.runComplianceBtn.disabled) {
            el.runComplianceBtn.textContent = count > 0 ? `Cross-Check Selected (${count})` : "Cross-Check Selected";
        }
        if (el.runAllComplianceBtn && !el.runAllComplianceBtn.disabled) {
            el.runAllComplianceBtn.textContent = "Cross-Check All Ledgers";
        }
    }

    function renderComplianceLedgerSelector() {
        if (!el.complianceDropdownList || !el.complianceSelectedChips || !el.complianceDropdownLabel) return;
        const allDocs = state.allDocuments.length ? state.allDocuments : state.documents;
        const ledgerDocs = allDocs.filter(isTabularLedgerDoc);
        const otherDocs = allDocs.filter((d) => !isTabularLedgerDoc(d));
        const validLedgerIds = new Set(ledgerDocs.map((d) => d.id));

        state.complianceSelectedDocIds = state.complianceSelectedDocIds.filter((id) => validLedgerIds.has(id));
        const selectedSet = new Set(state.complianceSelectedDocIds);
        const selectedDocs = ledgerDocs.filter((d) => selectedSet.has(d.id));
        const count = selectedDocs.length;

        el.complianceDropdownLabel.textContent =
            count === 0 ? "Select Ledgers" : (count === 1 ? selectedDocs[0].filename : `${count} Ledgers Selected`);
        if (el.complianceDropdownCount) el.complianceDropdownCount.textContent = String(count);
        if (el.complianceDropdownFooterCount) {
            el.complianceDropdownFooterCount.textContent = `${count} ${count === 1 ? "ledger" : "ledgers"} selected`;
        }

        updateComplianceButtonLabels();

        if (!allDocs.length) {
            el.complianceDropdownList.innerHTML = `<div class="compliance-empty muted-text">No files uploaded yet. Upload files in Overview first.</div>`;
        } else {
            const prevScroll = el.complianceDropdownList.scrollTop;
            const parts = [];
            if (ledgerDocs.length) {
                parts.push(`<div class="multi-dropdown-section-label mono">Ledgers &amp; Tabular Files (${ledgerDocs.length})</div>`);
                for (const d of ledgerDocs) {
                    parts.push(renderMultiPickerItem(d, selectedSet.has(d.id)));
                }
            }
            if (otherDocs.length) {
                parts.push(`<div class="multi-dropdown-section-label mono">Policy &amp; PDF Files (${otherDocs.length})</div>`);
                for (const d of otherDocs) {
                    const isPolicy = isPolicyDocHint(d);
                    const roleNote = isPolicy ? "Policy • Auto-applied" : "Non-ledger";
                    const titleNote = isPolicy
                        ? "Uploaded policy PDFs are automatically applied as rule sources"
                        : "Only CSV and XLSX files can be added as ledgers";
                    parts.push(renderMultiPickerItem(d, false, true, roleNote, titleNote));
                }
            }
            el.complianceDropdownList.innerHTML = parts.join("");
            el.complianceDropdownList.scrollTop = prevScroll;
        }

        renderSelectedChips(
            el.complianceSelectedChips,
            selectedDocs,
            `Click files in the dropdown to add ledgers, or use &ldquo;Cross-Check All Ledgers&rdquo;.`
        );
    }

    async function handleRunCompliance(mode = "selected") {
        if (!el.runComplianceBtn || !el.complianceResultsBox) return;
        setPickerOpen(el.complianceDropdownBtn, el.complianceDropdownMenu, false);

        const isAll = mode === "all";
        const selectedIds = isAll ? [] : [...state.complianceSelectedDocIds];

        if (!isAll && !selectedIds.length) {
            el.complianceResultsBox.classList.remove("hidden");
            el.complianceKpiRow.innerHTML = `<span class="stat-chip">Click files in the dropdown to add ledgers first, or click &ldquo;Cross-Check All Ledgers&rdquo;.</span>`;
            el.complianceVerdictBox.classList.add("hidden");
            el.complianceFindingsList.innerHTML = "";
            return;
        }

        el.runComplianceBtn.disabled = true;
        if (el.runAllComplianceBtn) el.runAllComplianceBtn.disabled = true;
        if (isAll && el.runAllComplianceBtn) {
            el.runAllComplianceBtn.textContent = "Auditing All Ledgers...";
        } else {
            el.runComplianceBtn.textContent = "Auditing Selected...";
        }

        el.complianceResultsBox.classList.remove("hidden");
        el.complianceKpiRow.innerHTML = `<span class="stat-chip">Evaluating uploaded policies + US GAAP / IRS / SOX controls...</span>`;
        el.complianceVerdictBox.classList.add("hidden");
        el.complianceFindingsList.innerHTML = "";

        try {
            const payload = isAll ? { scope: "all" } : { doc_ids: selectedIds };
            const response = await fetch("/api/compliance-check", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });
            const data = await response.json();
            if (!response.ok) {
                el.complianceKpiRow.innerHTML = `<span class="stat-chip">${escapeHtml(data.error || "Compliance check failed.")}</span>`;
                return;
            }

            const comp = data.compliance || {};
            const sourcesLabel = Array.isArray(comp.policy_sources) ? comp.policy_sources.join(" • ") : "US GAAP / IRS / SOX";
            const checkedLedgers = Array.isArray(comp.checked_ledgers) ? comp.checked_ledgers : [];
            const ledgersCount = comp.checked_ledger_count ?? checkedLedgers.length;
            const ledgersTitle = checkedLedgers.map((l) => l.filename).filter(Boolean).join(", ");
            const ledgersSummary =
                checkedLedgers.length > 0 && checkedLedgers.length <= 2
                    ? `${ledgersCount} (${checkedLedgers.map((l) => l.filename).join(", ")})`
                    : String(ledgersCount);

            el.complianceKpiRow.innerHTML = `
                <span class="stat-chip" title="${escapeHtml(ledgersTitle)}">Ledgers Checked: <strong>${escapeHtml(ledgersSummary)}</strong></span>
                <span class="stat-chip">Uploaded Policies: <strong>${comp.uploaded_policy_count ?? 0}</strong></span>
                <span class="stat-chip">Rules Evaluated: <strong>${comp.rules_evaluated ?? 0}</strong></span>
                <span class="stat-chip">Total Flagged Rows: <strong>${comp.violations_count ?? 0}</strong></span>
                <span class="stat-chip">Sources: <strong>${escapeHtml(sourcesLabel)}</strong></span>
            `;

            if (comp.groq_verdict) {
                el.complianceVerdictBox.classList.remove("hidden");
                el.complianceVerdictBox.innerHTML = `
                    <div class="compliance-verdict-head">
                        <span class="qa-badge mono">${escapeHtml(comp.powered_by || "Compliance Review")}</span>
                    </div>
                    <div class="qa-answer">${renderBriefingMarkdown(comp.groq_verdict)}</div>
                `;
            }

            const findings = Array.isArray(comp.findings) ? comp.findings : [];
            if (!findings.length) {
                el.complianceFindingsList.innerHTML = `<div class="compliance-empty muted-text">${escapeHtml(comp.summary_text || "No policy or regulatory violations triggered across the evaluated ledgers.")}</div>`;
                return;
            }

            el.complianceFindingsList.innerHTML = findings
                .map((f) => {
                    const sevClass = `sev-${String(f.severity || "medium").toLowerCase()}`;
                    const riskClass = f.severity === "High" ? "risk-high" : (f.severity === "Medium" ? "risk-medium" : "risk-low");
                    const rowsHtml = (f.matching_rows || [])
                        .slice(0, 8)
                        .map(
                            (r) => `<button type="button" class="compliance-row-chip mono" data-jump-row="${r.row_number}" data-doc-id="${escapeHtml(f.doc_id || "")}">Row ${r.row_number} • ${escapeHtml(r.vendor)} • ${formatCurrency(r.amount)}</button>`
                        )
                        .join("");

                    return `
                        <article class="compliance-card ${sevClass}">
                            <div class="compliance-card-head">
                                <div>
                                    <span class="badge ${riskClass}">${escapeHtml(f.severity || "Medium")}</span>
                                    <span class="badge badge-neutral mono">${escapeHtml(f.rule_id || "")}</span>
                                    <strong class="compliance-title">${escapeHtml(f.rule_title || "")}</strong>
                                </div>
                                <span class="badge badge-format">${escapeHtml(f.filename || "")} • ${f.violation_count} hit(s)</span>
                            </div>
                            <p class="compliance-source muted-text">Control Source: ${escapeHtml(f.rule_source || "")}</p>
                            <p class="compliance-detail">${escapeHtml(f.detail || "")}</p>
                            ${rowsHtml ? `<div class="compliance-rows-wrap">${rowsHtml}</div>` : ""}
                        </article>`;
                })
                .join("");
        } catch (err) {
            el.complianceKpiRow.innerHTML = `<span class="stat-chip">Compliance check failed: ${escapeHtml(err.message)}</span>`;
        } finally {
            el.runComplianceBtn.disabled = false;
            if (el.runAllComplianceBtn) el.runAllComplianceBtn.disabled = false;
            updateComplianceButtonLabels();
        }
    }

    // Event bindings
    el.quickUploadBtn.addEventListener("click", () => {
        switchWorkspaceView("overview");
        el.pdfFileInput.click();
    });

    el.refreshBtn.addEventListener("click", () => {
        fetchDocuments(false);
    });

    el.dropZone.addEventListener("click", () => el.pdfFileInput.click());
    el.dropZone.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            el.pdfFileInput.click();
        }
    });

    el.dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        el.dropZone.classList.add("drag-over");
    });

    el.dropZone.addEventListener("dragleave", () => {
        el.dropZone.classList.remove("drag-over");
    });

    el.dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        el.dropZone.classList.remove("drag-over");
        if (e.dataTransfer?.files?.length) {
            setSelectedFiles(e.dataTransfer.files);
        }
    });

    el.pdfFileInput.addEventListener("change", () => {
        setSelectedFiles(el.pdfFileInput.files);
    });

    el.clearFileBtn.addEventListener("click", () => setSelectedFiles([]));
    el.pdfUploadForm.addEventListener("submit", handleUploadSubmit);

    el.documentsList.addEventListener("click", async (e) => {
        const delBtn = e.target.closest("[data-delete-doc-id]");
        if (delBtn) {
            e.stopPropagation();
            const docId = delBtn.dataset.deleteDocId;
            const doc = state.documents.find((d) => d.id === docId) || state.allDocuments.find((d) => d.id === docId);
            await deleteDocumentById(docId, doc?.filename || "");
            return;
        }
        const card = e.target.closest("[data-doc-id]");
        if (!card) return;
        const jumpBtn = e.target.closest("[data-jump-view]");
        const targetView = jumpBtn?.dataset.jumpView || "forensics";
        await selectDocument(card.dataset.docId);
        switchWorkspaceView(targetView);
        window.scrollTo({ top: 0, behavior: "smooth" });
    });

    if (el.activeDocSwitcher) {
        el.activeDocSwitcher.addEventListener("change", async () => {
            if (el.activeDocSwitcher.value) {
                await selectDocument(el.activeDocSwitcher.value);
            }
        });
    }

    async function handleReconcileSubmit(event) {
        event.preventDefault();
        const bankDocId = el.reconBankSelect?.value;
        const ledgerDocId = el.reconLedgerSelect?.value;
        const tolerance = Number(el.reconToleranceInput?.value || 0.01);
        if (!bankDocId || !ledgerDocId) return;

        el.reconcileBtn.disabled = true;
        el.reconcileBtn.textContent = "Reconciling...";
        try {
            const response = await fetch("/api/reconcile", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    bank_doc_id: bankDocId,
                    ledger_doc_id: ledgerDocId,
                    amount_tolerance: tolerance,
                }),
            });
            const data = await response.json();
            el.reconResultsBox.classList.remove("hidden");
            if (!response.ok) {
                el.reconKpiRow.innerHTML = `<span class="stat-chip">${escapeHtml(data.error || "Reconciliation failed.")}</span>`;
                el.reconTablesGrid.innerHTML = "";
                return;
            }
            const r = data.reconciliation;
            el.reconKpiRow.innerHTML = `
                <span class="stat-chip">Match Rate: <strong>${r.match_rate_pct}%</strong></span>
                <span class="stat-chip">Matched: <strong>${r.matched_count}</strong></span>
                <span class="stat-chip">Unmatched Bank: <strong>${r.unmatched_bank_count}</strong></span>
                <span class="stat-chip">Unmatched Ledger: <strong>${r.unmatched_ledger_count}</strong></span>
                <span class="stat-chip">Missing Receipts: <strong>${r.missing_receipts_count || 0}</strong></span>
                <span class="stat-chip">Bank Total: <strong>${formatCurrency(r.bank_total)}</strong></span>
                <span class="stat-chip">Ledger Total: <strong>${formatCurrency(r.ledger_total)}</strong></span>
                <span class="stat-chip">Net Variance: <strong>${formatCurrency(r.net_variance)}</strong></span>
            `;

            const renderReconRows = (title, items, showReason = false) => `
                <div class="recon-subcard">
                    <h4>${escapeHtml(title)} (${items.length})</h4>
                    ${items.length
                        ? `<div class="table-scroll"><table class="data-table">
                            <thead><tr><th>Row #</th><th>Date</th><th>Party / Ref</th><th>Amount</th>${showReason ? "<th>Reason / Source</th>" : ""}</tr></thead>
                            <tbody>${items.slice(0, 20).map((it) => `<tr><td>${it.row_number}</td><td>${escapeHtml(it.date || "—")}</td><td>${escapeHtml(it.party || it.reference || "—")}</td><td>${formatCurrency(it.amount)}</td>${showReason ? `<td>${escapeHtml(it.reason || it.source || "—")}</td>` : ""}</tr>`).join("")}</tbody>
                        </table></div>`
                        : `<p class="empty-muted">None — all entries validated cleanly.</p>`}
                </div>`;

            el.reconTablesGrid.innerHTML =
                renderReconRows(`Unmatched in ${r.bank_source}`, r.unmatched_bank || []) +
                renderReconRows(`Unmatched in ${r.ledger_source}`, r.unmatched_ledger || []) +
                renderReconRows(`Missing Receipts & Substantiation`, r.missing_receipts || [], true);
        } catch (err) {
            el.reconResultsBox.classList.remove("hidden");
            el.reconKpiRow.innerHTML = `<span class="stat-chip">Error: ${escapeHtml(err.message)}</span>`;
            el.reconTablesGrid.innerHTML = "";
        } finally {
            el.reconcileBtn.disabled = false;
            el.reconcileBtn.textContent = "Run Reconciliation";
        }
    }

    if (el.qaCitations) {
        el.qaCitations.addEventListener("click", async (e) => {
            const btn = e.target.closest("[data-open-doc]");
            if (!btn) return;
            const targetId = btn.dataset.openDoc;
            if (!targetId) return;
            await selectDocument(targetId);
            switchWorkspaceView("forensics");
            window.scrollTo({ top: 0, behavior: "smooth" });
        });
    }
    if (el.qaAnswerText) {
        el.qaAnswerText.addEventListener("click", (e) => {
            const btn = e.target.closest("[data-jump-row]");
            if (!btn || !state.selectedDocId) return;
            const rowNum = Math.max(1, Number(btn.dataset.jumpRow) || 1);
            const start = Math.max(1, rowNum - 5);
            const end = start + 99;
            switchWorkspaceView("data");
            el.tableSearchInput.value = "";
            fetchTableRange(start, end, "");
            el.tablePreviewWrapper?.scrollIntoView({ behavior: "smooth", block: "start" });
        });
    }

    el.searchInput.addEventListener("input", () => {
        clearTimeout(state.searchTimer);
        state.searchTimer = setTimeout(() => fetchDocuments(false), 250);
    });
    el.filterFormat.addEventListener("change", () => fetchDocuments(false));
    el.filterDocType.addEventListener("change", () => fetchDocuments(false));
    el.filterRiskLevel.addEventListener("change", () => fetchDocuments(false));

    if (el.mlTopRowsTable) {
        el.mlTopRowsTable.addEventListener("click", (e) => {
            const btn = e.target.closest("[data-jump-row]");
            if (!btn) return;
            const rowNum = Math.max(1, Number(btn.dataset.jumpRow) || 1);
            const start = Math.max(1, rowNum - 5);
            const end = start + 99;
            switchWorkspaceView("data");
            el.tableSearchInput.value = "";
            fetchTableRange(start, end, "");
            window.scrollTo({ top: 0, behavior: "smooth" });
        });
    }
    if (el.aiInsightBody) {
        el.aiInsightBody.addEventListener("click", (e) => {
            const btn = e.target.closest("[data-jump-row]");
            if (!btn) return;
            const rowNum = Math.max(1, Number(btn.dataset.jumpRow) || 1);
            const start = Math.max(1, rowNum - 5);
            const end = start + 99;
            switchWorkspaceView("data");
            el.tableSearchInput.value = "";
            fetchTableRange(start, end, "");
            window.scrollTo({ top: 0, behavior: "smooth" });
        });
    }
    if (el.reconcileForm) {
        el.reconcileForm.addEventListener("submit", handleReconcileSubmit);
    }

    document.querySelectorAll(".tab-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
            document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
            btn.classList.add("active");
            const target = document.getElementById(`tab-${btn.dataset.tab}`);
            if (target) target.classList.add("active");
        });
    });

    el.pageSelect.addEventListener("change", renderSelectedPageText);
    el.sectionRangeForm.addEventListener("submit", (e) => {
        e.preventDefault();
        fetchSectionRawRange(el.sectionStartRow.value, el.sectionEndRow.value);
    });
    el.sectionPrevRangeBtn.addEventListener("click", () => {
        const start = Math.max(1, Number(el.sectionStartRow.value) || 1);
        const end = Math.max(start, Number(el.sectionEndRow.value) || start + 99);
        const span = Math.min(300, end - start + 1);
        const prevStart = Math.max(1, start - span);
        fetchSectionRawRange(prevStart, prevStart + span - 1);
    });
    el.sectionNextRangeBtn.addEventListener("click", () => {
        const start = Math.max(1, Number(el.sectionStartRow.value) || 1);
        const end = Math.max(start, Number(el.sectionEndRow.value) || start + 99);
        const span = Math.min(300, end - start + 1);
        const nextStart = end + 1;
        fetchSectionRawRange(nextStart, nextStart + span - 1);
    });
    el.tableRangeForm.addEventListener("submit", (e) => {
        e.preventDefault();
        fetchTableRange(el.tableStartRow.value, el.tableEndRow.value, el.tableSearchInput.value);
    });
    el.tablePrevRangeBtn.addEventListener("click", () => {
        const start = Math.max(1, Number(el.tableStartRow.value) || 1);
        const end = Math.max(start, Number(el.tableEndRow.value) || start + 99);
        const span = Math.min(300, end - start + 1);
        const prevStart = Math.max(1, start - span);
        const prevEnd = prevStart + span - 1;
        fetchTableRange(prevStart, prevEnd, el.tableSearchInput.value);
    });
    el.tableNextRangeBtn.addEventListener("click", () => {
        const start = Math.max(1, Number(el.tableStartRow.value) || 1);
        const end = Math.max(start, Number(el.tableEndRow.value) || start + 99);
        const span = Math.min(300, end - start + 1);
        const nextStart = end + 1;
        const nextEnd = nextStart + span - 1;
        fetchTableRange(nextStart, nextEnd, el.tableSearchInput.value);
    });
    el.tableResetRangeBtn.addEventListener("click", () => {
        el.tableSearchInput.value = "";
        fetchTableRange(1, 100, "");
    });
    el.runAiAuditBtn.addEventListener("click", handleRunAiAudit);
    if (el.reviewQuickDecisions) {
        el.reviewQuickDecisions.addEventListener("click", (e) => {
            const pill = e.target.closest("[data-review-choice]");
            if (!pill) return;
            el.reviewStatusSelect.value = pill.dataset.reviewChoice || "Pending Review";
            updateReviewDecisionUI();
        });
    }
    if (el.reviewStatusSelect) {
        el.reviewStatusSelect.addEventListener("change", updateReviewDecisionUI);
    }
    if (el.auditTrailToggleBtn) {
        el.auditTrailToggleBtn.addEventListener("click", () => {
            state.auditTrailExpanded = !state.auditTrailExpanded;
            renderAuditTrail(state.selectedDoc);
        });
    }
    if (el.auditTrailList) {
        el.auditTrailList.addEventListener("click", (e) => {
            const item = e.target.closest(".audit-item");
            if (item) {
                item.classList.toggle("expanded");
            }
        });
    }
    if (el.lineReviewList) {
        el.lineReviewList.addEventListener("click", async (e) => {
            const jumpBtn = e.target.closest("[data-jump-line-row]");
            if (jumpBtn) {
                const rowNum = Math.max(1, Number(jumpBtn.dataset.jumpLineRow) || 1);
                const start = Math.max(1, rowNum - 5);
                switchWorkspaceView("data");
                el.tableSearchInput.value = "";
                fetchTableRange(start, start + 99, "");
                window.scrollTo({ top: 0, behavior: "smooth" });
                return;
            }
            const actionBtn = e.target.closest("[data-line-key][data-line-decision]");
            if (!actionBtn || actionBtn.disabled) return;
            const itemKey = actionBtn.dataset.lineKey;
            const decision = actionBtn.dataset.lineDecision;
            const card = actionBtn.closest("[data-line-card]");
            const noteInput = card ? card.querySelector("[data-line-note]") : null;
            const noteVal = noteInput ? noteInput.value : "";
            actionBtn.disabled = true;
            try {
                await submitLineItemReview(itemKey, decision, noteVal);
            } finally {
                actionBtn.disabled = false;
            }
        });
    }
    el.reviewForm.addEventListener("submit", handleReviewSubmit);
    if (el.reviewResetBtn) {
        el.reviewResetBtn.addEventListener("click", handleReviewReset);
    }
    el.deleteDocBtn.addEventListener("click", handleDeleteSelected);
    function bindMultiFilePicker({
        btnEl,
        menuEl,
        listEl,
        selectAllBtn,
        clearBtn,
        doneBtn,
        chipsEl,
        getStateIds,
        setStateIds,
        getSelectableDocs,
        renderFn,
    }) {
        if (btnEl && menuEl) {
            btnEl.addEventListener("click", (e) => {
                e.stopPropagation();
                const willOpen = menuEl.classList.contains("hidden");
                closeAllMultiPickers(willOpen ? menuEl : null);
                setPickerOpen(btnEl, menuEl, willOpen);
            });
            menuEl.addEventListener("click", (e) => {
                e.stopPropagation();
            });
        }
        if (listEl) {
            listEl.addEventListener("click", (e) => {
                const item = e.target.closest("[data-picker-doc-id]");
                if (!item || item.disabled) return;
                const docId = item.dataset.pickerDocId;
                if (!docId) return;
                const current = [...getStateIds()];
                const idx = current.indexOf(docId);
                if (idx >= 0) {
                    current.splice(idx, 1);
                } else {
                    current.push(docId);
                }
                setStateIds(current);
                renderFn();
            });
        }
        if (selectAllBtn) {
            selectAllBtn.addEventListener("click", () => {
                setStateIds(getSelectableDocs().map((d) => d.id));
                renderFn();
            });
        }
        if (clearBtn) {
            clearBtn.addEventListener("click", () => {
                setStateIds([]);
                renderFn();
            });
        }
        if (doneBtn && btnEl && menuEl) {
            doneBtn.addEventListener("click", () => {
                setPickerOpen(btnEl, menuEl, false);
            });
        }
        if (chipsEl) {
            chipsEl.addEventListener("click", (e) => {
                const rmBtn = e.target.closest("[data-remove-picker-doc]");
                if (!rmBtn) return;
                const docId = rmBtn.dataset.removePickerDoc;
                setStateIds(getStateIds().filter((id) => id !== docId));
                renderFn();
            });
        }
    }

    el.qaForm.addEventListener("submit", handleQaSubmit);
    if (el.qaAskAllBtn) {
        el.qaAskAllBtn.addEventListener("click", () => runQaQuery("all"));
    }
    bindMultiFilePicker({
        btnEl: el.qaDropdownBtn,
        menuEl: el.qaDropdownMenu,
        listEl: el.qaDropdownList,
        selectAllBtn: el.qaSelectAllBtn,
        clearBtn: el.qaClearSelectionBtn,
        doneBtn: el.qaDropdownDoneBtn,
        chipsEl: el.qaSelectedChips,
        getStateIds: () => state.qaSelectedDocIds,
        setStateIds: (ids) => {
            state.qaSelectedDocIds = ids;
        },
        getSelectableDocs: () => (state.allDocuments.length ? state.allDocuments : state.documents),
        renderFn: renderQaFileSelector,
    });
    bindMultiFilePicker({
        btnEl: el.complianceDropdownBtn,
        menuEl: el.complianceDropdownMenu,
        listEl: el.complianceDropdownList,
        selectAllBtn: el.complianceSelectAllBtn,
        clearBtn: el.complianceClearSelectionBtn,
        doneBtn: el.complianceDropdownDoneBtn,
        chipsEl: el.complianceSelectedChips,
        getStateIds: () => state.complianceSelectedDocIds,
        setStateIds: (ids) => {
            state.complianceSelectedDocIds = ids;
        },
        getSelectableDocs: () => (state.allDocuments.length ? state.allDocuments : state.documents).filter(isTabularLedgerDoc),
        renderFn: renderComplianceLedgerSelector,
    });
    document.addEventListener("click", (e) => {
        if (el.qaFilePicker && el.qaDropdownMenu && !el.qaDropdownMenu.classList.contains("hidden") && !el.qaFilePicker.contains(e.target)) {
            setPickerOpen(el.qaDropdownBtn, el.qaDropdownMenu, false);
        }
        if (
            el.complianceLedgerPicker &&
            el.complianceDropdownMenu &&
            !el.complianceDropdownMenu.classList.contains("hidden") &&
            !el.complianceLedgerPicker.contains(e.target)
        ) {
            setPickerOpen(el.complianceDropdownBtn, el.complianceDropdownMenu, false);
        }
    });
    document.addEventListener("keydown", (e) => {
        if (e.key === "Escape") {
            closeAllMultiPickers(null);
        }
    });
    if (el.runComplianceBtn) {
        el.runComplianceBtn.addEventListener("click", () => handleRunCompliance("selected"));
    }
    if (el.runAllComplianceBtn) {
        el.runAllComplianceBtn.addEventListener("click", () => handleRunCompliance("all"));
    }
    if (el.complianceFindingsList) {
        el.complianceFindingsList.addEventListener("click", async (e) => {
            const btn = e.target.closest("[data-jump-row][data-doc-id]");
            if (!btn) return;
            const targetDocId = btn.dataset.docId;
            const rowNum = Math.max(1, Number(btn.dataset.jumpRow) || 1);
            if (targetDocId && targetDocId !== state.selectedDocId) {
                await selectDocument(targetDocId);
            }
            const start = Math.max(1, rowNum - 5);
            const end = start + 99;
            switchWorkspaceView("data");
            el.tableSearchInput.value = "";
            fetchTableRange(start, end, "");
            window.scrollTo({ top: 0, behavior: "smooth" });
        });
    }

    document.querySelectorAll(".prompt-chip").forEach((chip) => {
        chip.addEventListener("click", () => {
            el.qaQuestionInput.value = chip.dataset.prompt || "";
            el.qaQuestionInput.focus();
        });
    });

    if (el.workspaceNav) {
        el.workspaceNav.addEventListener("click", (e) => {
            const btn = e.target.closest(".nav-item[data-view]");
            if (!btn) return;
            const view = btn.dataset.view || "overview";
            switchWorkspaceView(view);
            window.scrollTo({ top: 0, behavior: "smooth" });
        });
    }

    document.querySelectorAll(".spotlight-card").forEach((card) => {
        card.addEventListener("mousemove", (e) => {
            const rect = card.getBoundingClientRect();
            card.style.setProperty("--mx", `${e.clientX - rect.left}px`);
            card.style.setProperty("--my", `${e.clientY - rect.top}px`);
        });
    });

    // Initial load: start cleanly on Overview & Upload
    switchWorkspaceView("overview");
    fetchDocuments(true);
})();
