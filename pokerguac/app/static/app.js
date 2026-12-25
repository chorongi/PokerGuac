/* PokerGuac Web UI — 100% Offline Container-Ready Client (ADR-05) */
(function () {
  "use strict";

  const ACTION_LABELS = [
    "Fold",
    "Check / Call",
    "33% Pot",
    "75% Pot",
    "100% Pot",
    "All-In",
  ];

  const SUIT_SYMBOLS = {
    s: "\u2660",
    h: "\u2665",
    d: "\u2666",
    c: "\u2663",
  };

  const state = {
    sessionKind: "session", // "session" | "tournament"
    urlBenchmarkMode: false,
    sessionId: null,
    tournamentId: null,
    seatToken: null,
    clientState: null,
    availableBots: [],
    unitMode: "chips", // "chips" | "bb"
    uiPrefs: {
      deckStyle: "2color",
      hotkeysEnabled: true,
      confirmAllinModal: false,
    },
    standingsCollapsed: false,
    ws: null,
    wsReconnectTimer: null,
    autoplayActive: false,
    autoplayTimer: null,
    shotClockTimer: null,
    shotClockAnchorPerfMs: 0,
    shotClockRemainingSnapshotMs: null,
    pendingAllInPayload: null,
    winnerModalDismissedKey: null,
    lastHumanMoveKey: null,
    dismissedMoveKey: null,
    bustModalShownForTid: null,
    tournResultsDismissedKey: null,
    lastBetRangeKey: null,
    lastHistoryCount: -1,
    busyRequest: false,
  };

  const dom = {};

  function $(id) {
    return document.getElementById(id);
  }

  function cacheDom() {
    dom.appShell = $("app-shell");
    dom.modeBadge = $("mode-badge");
    dom.handBadge = $("hand-badge");
    dom.streetBadge = $("street-badge");
    dom.blindsBadge = $("blinds-badge");
    dom.wsStatus = $("ws-status");

    dom.toggleUnits = $("toggle-units");
    dom.unitsLabel = $("units-label");
    dom.toggleDeckStyle = $("toggle-deck-style");
    dom.deckStyleLabel = $("deck-style-label");
    dom.toggleHotkeys = $("toggle-hotkeys");
    dom.hotkeysLabel = $("hotkeys-label");
    dom.toggleConfirmAllin = $("toggle-confirm-allin");
    dom.confirmAllinLabel = $("confirm-allin-label");
    dom.btnNewTable = $("btn-new-table");

    dom.potAmount = $("pot-amount");
    dom.potSub = $("pot-sub");
    dom.sidePots = $("side-pots");
    dom.boardCards = $("board-cards");
    dom.handResultBanner = $("hand-result-banner");
    dom.handResultText = $("hand-result-text");
    dom.seatsLayer = $("seats-layer");

    dom.actionControls = $("action-controls");
    dom.shotClockWrap = $("shot-clock-wrap");
    dom.shotClockBar = $("shot-clock-bar");
    dom.shotClockText = $("shot-clock-text");

    dom.btnFold = $("btn-fold");
    dom.btnCheckCall = $("btn-check-call");
    dom.checkCallLabel = $("check-call-label");
    dom.btnBet33 = $("btn-bet-33");
    dom.bet33Val = $("bet-33-val");
    dom.btnBet75 = $("btn-bet-75");
    dom.bet75Val = $("bet-75-val");
    dom.btnBetPot = $("btn-bet-pot");
    dom.betPotVal = $("bet-pot-val");
    dom.btnAllIn = $("btn-all-in");
    dom.allInVal = $("all-in-val");
    dom.betSlider = $("bet-slider");
    dom.betInput = $("bet-input");
    dom.btnRaiseSubmit = $("btn-raise-submit");
    dom.controlStatus = $("control-status");
    dom.btnNextHand = $("btn-next-hand");

    dom.spectatorControls = $("spectator-controls");
    dom.btnStepTurn = $("btn-step-turn");
    dom.btnAutoplay = $("btn-autoplay");
    dom.autoplaySpeed = $("autoplay-speed");
    dom.autoplaySpeedLabel = $("autoplay-speed-label");
    dom.toggleRevealCards = $("toggle-reveal-cards");
    dom.btnSpectatorNextHand = $("btn-spectator-next-hand");

    dom.botPolicyHud = $("bot-policy-hud");
    dom.hudCriticValue = $("hud-critic-value");
    dom.hudActorInfo = $("hud-actor-info");
    dom.hudLastAction = $("hud-last-action");
    dom.hudProbBars = $("hud-prob-bars");

    dom.handHistoryLog = $("hand-history-log");
    dom.historyCount = $("history-count");

    dom.newTableModal = $("new-table-modal");
    dom.newTableForm = $("new-table-form");
    dom.btnCloseModal = $("btn-close-modal");
    dom.btnCancelModal = $("btn-cancel-modal");
    dom.cfgMode = $("cfg-mode");
    dom.cfgNumPlayers = $("cfg-num-players");
    dom.cfgStackBb = $("cfg-stack-bb");
    dom.cfgShotClock = $("cfg-shot-clock");
    dom.cfgBotPreset = $("cfg-bot-preset");
    dom.cfgBotCustom = $("cfg-bot-custom");
    dom.cfgDeckStyle = $("cfg-deck-style");
    dom.cfgHotkeys = $("cfg-hotkeys");
    dom.cfgConfirmAllin = $("cfg-confirm-allin");
    dom.cfgRevealCards = $("cfg-reveal-cards");
    dom.cfgRevealRow = $("cfg-reveal-row");
    dom.modalError = $("modal-error");

    dom.confirmAllinModal = $("confirm-allin-modal");
    dom.confirmAllinMessage = $("confirm-allin-message");
    dom.btnCancelAllin = $("btn-cancel-allin");
    dom.btnConfirmAllin = $("btn-confirm-allin");

    dom.winnerModal = $("winner-modal");
    dom.btnCloseWinnerModal = $("btn-close-winner-modal");
    dom.winnerHeadline = $("winner-headline");
    dom.winnerDetails = $("winner-details");
    dom.winnerModalError = $("winner-modal-error");
    dom.btnDownloadHistory = $("btn-download-history");
    dom.btnRefreshGame = $("btn-refresh-game");

    // Tournament DOM elements
    dom.tournamentStrip = $("tournament-strip");
    dom.tournRoundPill = $("tourn-round-pill");
    dom.tournLevelPill = $("tourn-level-pill");
    dom.tournRebuyPill = $("tourn-rebuy-pill");
    dom.tournPlayersPill = $("tourn-players-pill");
    dom.tournPoolPill = $("tourn-pool-pill");
    dom.tournTableBar = $("tourn-table-bar");
    dom.btnPrevTable = $("btn-prev-table");
    dom.tournTablePills = $("tourn-table-pills");
    dom.btnNextTable = $("btn-next-table");

    dom.tournBanners = $("tourn-banners");
    dom.tournPeekBanner = $("tourn-peek-banner");
    dom.tournPeekText = $("tourn-peek-text");
    dom.btnReturnMyTable = $("btn-return-my-table");
    dom.tournTransferBanner = $("tourn-transfer-banner");
    dom.tournTransferText = $("tourn-transfer-text");
    dom.btnDismissTransfer = $("btn-dismiss-transfer");
    dom.tournPostbustBanner = $("tourn-postbust-banner");
    dom.tournPostbustText = $("tourn-postbust-text");
    dom.btnStripNextRound = $("btn-strip-next-round");
    dom.btnStripSimFinish = $("btn-strip-sim-finish");

    dom.tournamentStandingsPanel = $("tournament-standings-panel");
    dom.tournPayoutsSummary = $("tourn-payouts-summary");
    dom.btnToggleStandings = $("btn-toggle-standings");
    dom.tournStandingsBody = $("tourn-standings-body");

    dom.cfgCashSeatsField = $("cfg-cash-seats-field");
    dom.cfgCashStackField = $("cfg-cash-stack-field");
    dom.tournamentCfgSection = $("tournament-cfg-section");
    dom.cfgTournPlayers = $("cfg-tourn-players");
    dom.cfgTournHpl = $("cfg-tourn-hpl");
    dom.cfgTournRebuyCutoff = $("cfg-tourn-rebuy-cutoff");
    dom.cfgTournMaxRebuys = $("cfg-tourn-max-rebuys");
    dom.cfgTournBotRebuys = $("cfg-tourn-bot-rebuys");
    dom.cfgTournUnlimRow = $("cfg-tourn-unlim-row");
    dom.cfgTournHumanUnlimited = $("cfg-tourn-human-unlimited");

    dom.tournamentRebuyModal = $("tournament-rebuy-modal");
    dom.tournRebuySummary = $("tourn-rebuy-summary");
    dom.tournRebuyMeta = $("tourn-rebuy-meta");
    dom.tournRebuyError = $("tourn-rebuy-error");
    dom.btnTournRebuyAccept = $("btn-tourn-rebuy-accept");
    dom.btnTournRebuyDecline = $("btn-tourn-rebuy-decline");

    dom.tournamentBustModal = $("tournament-bust-modal");
    dom.btnCloseBustModal = $("btn-close-bust-modal");
    dom.tournBustSummary = $("tourn-bust-summary");
    dom.tournBustError = $("tourn-bust-error");
    dom.btnTournSpectateRest = $("btn-tourn-spectate-rest");
    dom.btnTournSimFinish = $("btn-tourn-sim-finish");

    dom.tournamentResultsModal = $("tournament-results-modal");
    dom.btnCloseTournResults = $("btn-close-tourn-results");
    dom.tournChampionHeadline = $("tourn-champion-headline");
    dom.tournHumanSummary = $("tourn-human-summary");
    dom.tournResultsTbody = $("tourn-results-tbody");
    dom.tournResultsError = $("tourn-results-error");
    dom.btnTournDownloadHistory = $("btn-tourn-download-history");
    dom.btnTournNew = $("btn-tourn-new");
  }

  function formatAmount(chips, bb) {
    if (chips === null || chips === undefined) return "--";
    if (state.unitMode === "bb" && bb > 0) {
      const val = chips / bb;
      return `${Number.isInteger(val) ? val : val.toFixed(1)} BB`;
    }
    return Number(chips).toLocaleString("en-US");
  }

  function formatBbSub(chips, bb) {
    if (!bb || bb <= 0) return "";
    const val = chips / bb;
    return `${val.toFixed(1)} BB`;
  }

  async function apiRequest(path, options = {}) {
    const headers = Object.assign(
      { "Content-Type": "application/json" },
      options.headers || {}
    );
    if (state.seatToken && !headers["X-Seat-Token"]) {
      headers["X-Seat-Token"] = state.seatToken;
    }
    const resp = await fetch(path, {
      method: options.method || "GET",
      headers,
      body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
    });
    let data = null;
    try {
      data = await resp.json();
    } catch (_err) {
      data = null;
    }
    if (!resp.ok) {
      const msg = (data && data.detail) || `HTTP ${resp.status}`;
      throw new Error(msg);
    }
    return data;
  }

  async function sendUiEvent(payload) {
    if (!state.seatToken) return null;
    if (state.sessionKind === "tournament" && state.tournamentId) {
      const evtType = String((payload && (payload.event_type || payload.event || payload.type)) || "ui_event");
      const details = Object.assign({}, (payload && payload.details) || {});
      if (payload && typeof payload === "object") {
        Object.keys(payload).forEach((k) => {
          if (k !== "event_type" && k !== "event" && k !== "type" && k !== "details") {
            details[k] = payload[k];
          }
        });
      }
      try {
        return await apiRequest(`/api/tournaments/${encodeURIComponent(state.tournamentId)}/ui_event`, {
          method: "POST",
          body: { event_type: evtType, details },
        });
      } catch (_err) {
        return null;
      }
    }
    if (!state.sessionId) return null;
    try {
      return await apiRequest(`/api/sessions/${encodeURIComponent(state.sessionId)}/ui_event`, {
        method: "POST",
        body: payload,
      });
    } catch (_err) {
      return null;
    }
  }

  function setStatusMessage(text, isError = false) {
    dom.controlStatus.textContent = text;
    dom.controlStatus.classList.toggle("status-error", Boolean(isError));
  }

  function closeWebSocket() {
    if (state.wsReconnectTimer) {
      clearTimeout(state.wsReconnectTimer);
      state.wsReconnectTimer = null;
    }
    if (state.ws) {
      try {
        state.ws.onclose = null;
        state.ws.onerror = null;
        state.ws.onmessage = null;
        state.ws.close();
      } catch (_err) {
        // ignore
      }
      state.ws = null;
    }
    updateWsStatus(false);
  }

  function updateWsStatus(connected) {
    dom.wsStatus.textContent = connected ? "WS Live" : "Connecting";
    dom.wsStatus.classList.toggle("ws-connected", connected);
    dom.wsStatus.classList.toggle("ws-disconnected", !connected);
  }

  function connectWebSocket() {
    closeWebSocket();
    const isTourn = state.sessionKind === "tournament";
    const activeId = isTourn ? state.tournamentId : state.sessionId;
    if (!activeId || !state.seatToken) return;

    const proto = window.location.protocol === "https:" ? "wss://" : "ws://";
    const wsPath = isTourn
      ? `/ws/tournaments/${encodeURIComponent(activeId)}`
      : `/ws/sessions/${encodeURIComponent(activeId)}`;
    const url =
      proto +
      window.location.host +
      `${wsPath}?token=${encodeURIComponent(state.seatToken)}`;

    const ws = new WebSocket(url);
    state.ws = ws;

    ws.onopen = function () {
      updateWsStatus(true);
    };

    ws.onmessage = function (event) {
      try {
        const msg = JSON.parse(event.data);
        if (!msg || typeof msg.state_version !== "number") return;
        if (isTourn && msg.tournament_id === state.tournamentId) {
          applyClientState(msg);
        } else if (!isTourn && msg.session_id === state.sessionId) {
          applyClientState(msg);
        }
      } catch (_err) {
        // ignore malformed frames
      }
    };

    ws.onclose = function () {
      updateWsStatus(false);
      const stillActive = isTourn ? state.tournamentId : state.sessionId;
      if (stillActive && state.seatToken) {
        state.wsReconnectTimer = setTimeout(connectWebSocket, 1200);
      }
    };

    ws.onerror = function () {
      updateWsStatus(false);
    };
  }

  function buildMoveKey(mv) {
    if (!mv) return null;
    return `${mv.round_number}:${mv.from_table_id}:${mv.from_seat}->${mv.to_table_id}:${mv.to_seat}:${mv.reason}`;
  }

  function applyClientState(nextState) {
    if (!nextState) return;
    const isTourn = nextState.session_kind === "tournament";
    if (isTourn) {
      if (
        state.clientState &&
        state.clientState.tournament_id === nextState.tournament_id &&
        typeof nextState.state_version === "number" &&
        nextState.state_version < state.clientState.state_version
      ) {
        return;
      }
      state.sessionKind = "tournament";
      state.clientState = nextState;
      if (nextState.benchmark_settings) {
        const bs = nextState.benchmark_settings;
        if (bs.card_style === "four_color") state.uiPrefs.deckStyle = "4color";
        else if (bs.card_style === "two_color") state.uiPrefs.deckStyle = "2color";
        if (typeof bs.hotkeys_enabled === "boolean") {
          state.uiPrefs.hotkeysEnabled = bs.hotkeys_enabled;
        }
        if (typeof bs.confirm_allin_modal === "boolean") {
          state.uiPrefs.confirmAllinModal = bs.confirm_allin_modal;
        }
      }
      if (nextState.status === "completed" && state.autoplayActive) {
        stopAutoplay();
      }
      const mvKey = buildMoveKey(nextState.latest_human_move);
      if (mvKey && mvKey !== state.lastHumanMoveKey) {
        state.lastHumanMoveKey = mvKey;
        state.dismissedMoveKey = null;
      }
      if (
        nextState.shot_clock &&
        nextState.shot_clock.enabled &&
        typeof nextState.shot_clock.remaining_ms === "number"
      ) {
        state.shotClockRemainingSnapshotMs = nextState.shot_clock.remaining_ms;
        state.shotClockAnchorPerfMs = performance.now();
      } else {
        state.shotClockRemainingSnapshotMs = null;
      }
      renderAll();
      return;
    }

    if (
      state.clientState &&
      state.clientState.session_id === nextState.session_id &&
      typeof nextState.state_version === "number" &&
      nextState.state_version < state.clientState.state_version
    ) {
      return;
    }

    state.sessionKind = "session";
    state.clientState = nextState;
    if (nextState.game_over && state.autoplayActive) {
      stopAutoplay();
    }
    if (!nextState.game_over) {
      state.winnerModalDismissedKey = null;
    }
    if (typeof nextState.shot_clock_remaining_ms === "number") {
      state.shotClockRemainingSnapshotMs = nextState.shot_clock_remaining_ms;
      state.shotClockAnchorPerfMs = performance.now();
    } else {
      state.shotClockRemainingSnapshotMs = null;
    }

    renderAll();
  }

  function createCardElement(card, small = false) {
    const slot = document.createElement("div");
    slot.className = "card-slot" + (small ? " card-sm" : "");

    if (!card) {
      slot.classList.add("card-back");
      const img = document.createElement("img");
      img.src = "/assets/poker_deck/back.png";
      img.alt = "Hidden card";
      slot.appendChild(img);
      return slot;
    }

    slot.dataset.code = card.code;
    slot.dataset.suit = card.suit;
    slot.dataset.rank = card.rank;

    const img = document.createElement("img");
    img.src = card.asset;
    img.alt = card.pretty || card.code;
    slot.appendChild(img);

    const badge = document.createElement("span");
    badge.className = "card-suit-badge";
    badge.textContent = SUIT_SYMBOLS[card.suit] || card.suit;
    slot.appendChild(badge);

    return slot;
  }

  function renderTopBar(cs) {
    const mode = cs.mode || "play";
    dom.appShell.classList.toggle("benchmark-mode", mode === "benchmark");

    const deckStyle =
      (cs.benchmark_settings && cs.benchmark_settings.deck_style) || "2color";
    dom.appShell.classList.toggle("deck-4color", deckStyle === "4color");
    dom.appShell.classList.toggle("deck-2color", deckStyle !== "4color");
    dom.deckStyleLabel.textContent = deckStyle === "4color" ? "4-Color" : "2-Color";

    const hotkeysEnabled = Boolean(
      cs.benchmark_settings && cs.benchmark_settings.hotkeys_enabled
    );
    dom.appShell.classList.toggle("hide-hotkeys", !hotkeysEnabled || mode === "spectator");
    dom.hotkeysLabel.textContent = hotkeysEnabled ? "ON" : "OFF";

    const confirmAllin = Boolean(
      cs.benchmark_settings && cs.benchmark_settings.confirm_allin_modal
    );
    dom.confirmAllinLabel.textContent = confirmAllin ? "ON" : "OFF";

    const isSpectator = mode === "spectator";
    dom.toggleHotkeys.classList.toggle("hidden", isSpectator);
    dom.toggleConfirmAllin.classList.toggle("hidden", isSpectator);

    dom.modeBadge.textContent = mode.toUpperCase();
    dom.modeBadge.className = "badge badge-mode mode-" + mode;
    dom.handBadge.textContent = `Hand #${cs.hand_number}`;
    dom.streetBadge.textContent = (cs.street && cs.street.name) || "PREFLOP";
    dom.blindsBadge.textContent = `${cs.sb} / ${cs.bb}` + (cs.ante ? ` (${cs.ante})` : "");
    dom.unitsLabel.textContent = state.unitMode === "bb" ? "BB" : "Chips";
  }

  function seatWonAmount(s) {
    return s && s.won_amount !== undefined && s.won_amount !== null
      ? s.won_amount
      : (s && s.payout) || 0;
  }

  function renderBoardAndPot(cs) {
    const displayPot =
      !cs.hand_in_progress &&
      cs.contested_pot !== undefined &&
      cs.contested_pot !== null
        ? cs.contested_pot
        : cs.total_pot;
    dom.potAmount.textContent = formatAmount(displayPot, cs.bb);
    dom.potSub.textContent = state.unitMode === "bb"
      ? `${Number(displayPot).toLocaleString("en-US")} chips`
      : formatBbSub(displayPot, cs.bb);

    dom.sidePots.innerHTML = "";
    if (Array.isArray(cs.pots) && cs.pots.length > 1) {
      cs.pots.forEach((pot, idx) => {
        const pill = document.createElement("span");
        pill.className = "side-pot-pill";
        const label = idx === 0 ? "Main" : `Side ${idx}`;
        pill.textContent = `${label}: ${formatAmount(pot.amount, cs.bb)}`;
        dom.sidePots.appendChild(pill);
      });
    }

    dom.boardCards.innerHTML = "";
    const board = Array.isArray(cs.board) ? cs.board : [];
    for (let i = 0; i < 5; i += 1) {
      if (i < board.length) {
        dom.boardCards.appendChild(createCardElement(board[i], false));
      } else {
        const empty = document.createElement("div");
        empty.className = "board-placeholder";
        dom.boardCards.appendChild(empty);
      }
    }

    if (!cs.hand_in_progress && cs.hand_over) {
      const winners = (cs.seats || []).filter((s) => seatWonAmount(s) > 0);
      if (winners.length > 0) {
        const summary = winners
          .map((w) => {
            const cat = w.hand_category_label ? ` (${w.hand_category_label})` : "";
            const name = w.is_human ? "Hero" : (w.display_name || w.player_id);
            return `${name} wins ${formatAmount(seatWonAmount(w), cs.bb)}${cat}`;
          })
          .join(" • ");
        dom.handResultText.textContent = summary;
        dom.handResultBanner.classList.remove("hidden");
      } else {
        dom.handResultBanner.classList.add("hidden");
      }
    } else {
      dom.handResultBanner.classList.add("hidden");
    }
  }

  function renderSeats(cs) {
    dom.seatsLayer.innerHTML = "";
    const occupied = (cs.seats || []).filter((s) => s.occupied);
    if (occupied.length === 0) return;

    // Anchor human_seat (or first occupied seat in spectator) at bottom-center
    const anchorSeatIdx =
      cs.human_seat !== null && cs.human_seat !== undefined
        ? cs.human_seat
        : occupied[0].seat_idx;

    const anchorPos = occupied.findIndex((s) => s.seat_idx === anchorSeatIdx);
    const ordered =
      anchorPos >= 0
        ? occupied.slice(anchorPos).concat(occupied.slice(0, anchorPos))
        : occupied;

    const total = ordered.length;
    const centerX = 50;
    const centerY = 49;
    const radiusX = 41.5;
    const radiusY = 38;

    ordered.forEach((seat, k) => {
      const theta = Math.PI / 2 + (2 * Math.PI * k) / total;
      const xPct = centerX + radiusX * Math.cos(theta);
      const yPct = centerY + radiusY * Math.sin(theta);

      const node = document.createElement("div");
      node.id = `seat-${seat.seat_idx}`;
      node.dataset.testid = `seat-${seat.seat_idx}`;
      node.className = "seat-node";
      if (seat.is_human) node.classList.add("is-human");
      if (seat.is_actor) node.classList.add("is-actor");
      if (seat.folded) node.classList.add("is-folded");
      if (!cs.hand_in_progress && seatWonAmount(seat) > 0) {
        node.classList.add("is-winner");
      }
      node.style.left = `${xPct.toFixed(2)}%`;
      node.style.top = `${yPct.toFixed(2)}%`;

      // Cards row
      const cardsRow = document.createElement("div");
      cardsRow.className = "seat-cards";
      if (Array.isArray(seat.hole_cards) && seat.hole_cards.length === 2) {
        cardsRow.appendChild(createCardElement(seat.hole_cards[0], true));
        cardsRow.appendChild(createCardElement(seat.hole_cards[1], true));
      } else if (seat.cards_hidden && !seat.folded && seat.in_hand) {
        cardsRow.appendChild(createCardElement(null, true));
        cardsRow.appendChild(createCardElement(null, true));
      }
      node.appendChild(cardsRow);

      // Seat Card Box
      const box = document.createElement("div");
      box.className = "seat-card-box";

      // Pucks (D / SB / BB)
      const pucks = document.createElement("div");
      pucks.className = "seat-pucks";
      if (seat.is_button) {
        const p = document.createElement("span");
        p.className = "puck puck-dealer";
        p.textContent = "D";
        p.title = "Dealer Button";
        pucks.appendChild(p);
      }
      if (seat.is_sb) {
        const p = document.createElement("span");
        p.className = "puck puck-sb";
        p.textContent = "SB";
        p.title = "Small Blind";
        pucks.appendChild(p);
      }
      if (seat.is_bb) {
        const p = document.createElement("span");
        p.className = "puck puck-bb";
        p.textContent = "BB";
        p.title = "Big Blind";
        pucks.appendChild(p);
      }
      if (pucks.children.length > 0) {
        box.appendChild(pucks);
      }

      const nameRow = document.createElement("div");
      nameRow.className = "seat-name-row";
      nameRow.textContent = seat.is_human
        ? `Hero (S${seat.seat_idx})`
        : (seat.display_name || seat.player_id);
      box.appendChild(nameRow);

      const stackEl = document.createElement("div");
      stackEl.className = "seat-stack";
      stackEl.dataset.testid = `seat-stack-${seat.seat_idx}`;
      stackEl.textContent = formatAmount(seat.stack, cs.bb);
      box.appendChild(stackEl);

      // Status tags
      if (!cs.hand_in_progress && seatWonAmount(seat) > 0) {
        const winTag = document.createElement("div");
        winTag.className = "seat-status-tag tag-payout";
        winTag.textContent = `+${formatAmount(seatWonAmount(seat), cs.bb)}`;
        box.appendChild(winTag);
      }
      if (seat.hand_category_label) {
        const catTag = document.createElement("div");
        catTag.className = "seat-status-tag tag-hand-cat";
        catTag.textContent = seat.hand_category_label;
        box.appendChild(catTag);
      } else if (seat.folded) {
        const foldTag = document.createElement("div");
        foldTag.className = "seat-status-tag tag-folded";
        foldTag.textContent = "Folded";
        box.appendChild(foldTag);
      } else if (seat.all_in) {
        const allinTag = document.createElement("div");
        allinTag.className = "seat-status-tag tag-allin";
        allinTag.textContent = "All-In";
        box.appendChild(allinTag);
      }

      node.appendChild(box);
      dom.seatsLayer.appendChild(node);

      // Street Bet Pill toward table center
      if (seat.street_bet && seat.street_bet > 0) {
        const betPill = document.createElement("div");
        betPill.className = "seat-bet-pill";
        betPill.textContent = formatAmount(seat.street_bet, cs.bb);
        const bx = xPct + (centerX - xPct) * 0.34;
        const by = yPct + (centerY - yPct) * 0.34;
        betPill.style.left = `${bx.toFixed(2)}%`;
        betPill.style.top = `${by.toFixed(2)}%`;
        dom.seatsLayer.appendChild(betPill);
      }
    });
  }

  function setButtonDisabled(btnEl, disabled) {
    btnEl.disabled = Boolean(disabled);
    const wrap = btnEl.closest(".control-btn-wrap");
    if (wrap) {
      wrap.classList.toggle("is-disabled", Boolean(disabled));
    }
  }

  function updateRaiseButtonText() {
    const cs = state.clientState;
    const rawVal = dom.betInput.value;
    if (cs && rawVal !== "" && !Number.isNaN(Number(rawVal))) {
      dom.btnRaiseSubmit.textContent = `Raise To ${formatAmount(Number(rawVal), activeBb(cs))}`;
    } else {
      dom.btnRaiseSubmit.textContent = "Raise To";
    }
  }

  function renderActionControls(cs) {
    const isSpectator = cs.mode === "spectator";
    dom.actionControls.classList.toggle("hidden", isSpectator);
    dom.spectatorControls.classList.toggle("hidden", !isSpectator);

    if (isSpectator) {
      renderSpectatorControls(cs);
      return;
    }

    const legal = cs.legal_actions;
    const isHumanTurn = Boolean(cs.hand_in_progress && legal && legal.actor_seat === cs.human_seat);
    const mask = legal ? legal.action_mask : [false, false, false, false, false, false];
    const buckets = (legal && legal.bucket_targets) || {};

    setButtonDisabled(dom.btnFold, !isHumanTurn || !mask[0]);
    setButtonDisabled(dom.btnCheckCall, !isHumanTurn || !mask[1]);
    setButtonDisabled(dom.btnBet33, !isHumanTurn || !mask[2]);
    setButtonDisabled(dom.btnBet75, !isHumanTurn || !mask[3]);
    setButtonDisabled(dom.btnBetPot, !isHumanTurn || !mask[4]);
    setButtonDisabled(dom.btnAllIn, !isHumanTurn || !mask[5]);

    if (isHumanTurn && legal) {
      dom.checkCallLabel.textContent =
        legal.cost_to_call > 0
          ? `Call ${formatAmount(legal.call_delta, cs.bb)}`
          : "Check";
    } else {
      dom.checkCallLabel.textContent = "Check / Call";
    }

    dom.bet33Val.textContent = mask[2] && buckets["2"] !== undefined ? formatAmount(buckets["2"], cs.bb) : "";
    dom.bet75Val.textContent = mask[3] && buckets["3"] !== undefined ? formatAmount(buckets["3"], cs.bb) : "";
    dom.betPotVal.textContent = mask[4] && buckets["4"] !== undefined ? formatAmount(buckets["4"], cs.bb) : "";
    dom.allInVal.textContent = mask[5] && buckets["5"] !== undefined ? formatAmount(buckets["5"], cs.bb) : "";

    const canRaise = Boolean(isHumanTurn && legal && legal.can_raise_open);
    dom.betSlider.disabled = !canRaise;
    dom.betInput.disabled = !canRaise;
    setButtonDisabled(dom.btnRaiseSubmit, !canRaise);

    if (canRaise && legal) {
      const rangeKey = `${cs.session_id}:${cs.hand_number}:${cs.state_version}:${legal.min_raise_to}:${legal.max_raise_to}`;
      dom.betSlider.min = String(legal.min_raise_to);
      dom.betSlider.max = String(legal.max_raise_to);
      dom.betInput.min = String(legal.min_raise_to);
      dom.betInput.max = String(legal.max_raise_to);
      if (state.lastBetRangeKey !== rangeKey) {
        state.lastBetRangeKey = rangeKey;
        dom.betSlider.value = String(legal.min_raise_to);
        dom.betInput.value = String(legal.min_raise_to);
      }
      updateRaiseButtonText();
    } else {
      state.lastBetRangeKey = null;
      dom.betSlider.min = "0";
      dom.betSlider.max = "0";
      dom.betSlider.value = "0";
      dom.betInput.min = "0";
      dom.betInput.max = "0";
      dom.betInput.value = "0";
      dom.btnRaiseSubmit.textContent = "Raise To";
    }

    // Next hand button & status
    if (!cs.hand_in_progress) {
      dom.btnNextHand.classList.remove("hidden");
      if (cs.game_over) {
        dom.btnNextHand.textContent = "Table Results / New Game";
        const tw = cs.table_winner;
        const champLabel = tw ? (tw.is_human ? "Hero" : tw.player_id) : "Winner";
        setStatusMessage(`Table Complete \u2014 ${champLabel} Wins!`);
      } else {
        dom.btnNextHand.textContent = "Next Hand";
        setStatusMessage(
          cs.last_timeout_applied ? "Hand ended (Shot-Clock Timeout)" : "Hand Complete"
        );
      }
    } else {
      dom.btnNextHand.textContent = "Next Hand";
      dom.btnNextHand.classList.add("hidden");
      if (isHumanTurn) {
        setStatusMessage("Your Turn");
      } else {
        setStatusMessage("Bots Acting...");
      }
    }

    // Shot clock visibility
    const showClock = Boolean(
      isHumanTurn && cs.shot_clock_sec && cs.shot_clock_sec > 0 && state.shotClockRemainingSnapshotMs !== null
    );
    dom.shotClockWrap.classList.toggle("hidden", !showClock);
    updateShotClockLoop(showClock);
  }

  function updateShotClockLoop(shouldRun) {
    if (state.shotClockTimer) {
      clearInterval(state.shotClockTimer);
      state.shotClockTimer = null;
    }
    if (!shouldRun || !state.clientState) return;

    const tick = () => {
      const cs = state.clientState;
      if (!cs || state.shotClockRemainingSnapshotMs === null) return;
      const durationSec =
        cs.session_kind === "tournament"
          ? (cs.shot_clock && cs.shot_clock.duration_sec)
          : cs.shot_clock_sec;
      if (!durationSec || durationSec <= 0) return;
      const elapsed = performance.now() - state.shotClockAnchorPerfMs;
      const remMs = Math.max(0, state.shotClockRemainingSnapshotMs - elapsed);
      const totalMs = durationSec * 1000;
      const pct = Math.max(0, Math.min(100, (remMs / totalMs) * 100));
      dom.shotClockBar.style.width = `${pct.toFixed(1)}%`;
      dom.shotClockText.textContent = `${(remMs / 1000).toFixed(1)}s`;
      if (remMs <= 0) {
        clearInterval(state.shotClockTimer);
        state.shotClockTimer = null;
        refreshState();
      }
    };

    tick();
    state.shotClockTimer = setInterval(tick, 100);
  }

  function renderSpectatorControls(cs) {
    dom.shotClockWrap.classList.add("hidden");
    updateShotClockLoop(false);

    if (cs.session_kind === "tournament") {
      const view = cs.viewed_table || {};
      const anyLive = Array.isArray(cs.tables_overview)
        ? cs.tables_overview.some((t) => Boolean(t && t.hand_in_progress))
        : Boolean(view.hand_in_progress);
      const isDone = cs.status === "completed";
      const inRound = cs.status === "in_round";
      dom.toggleRevealCards.checked = Boolean(cs.reveal_all_cards);
      dom.toggleRevealCards.disabled = cs.mode !== "tournament_spectator";
      dom.btnStepTurn.disabled = !inRound || !anyLive || isDone;
      dom.btnAutoplay.disabled = isDone;
      dom.btnSpectatorNextHand.textContent = isDone ? "Tournament Results" : "Next Round";
      dom.btnSpectatorNextHand.classList.toggle("hidden", inRound);
      dom.btnAutoplay.textContent = state.autoplayActive ? "Autoplay: Pause" : "Autoplay: Play";
      return;
    }

    dom.toggleRevealCards.disabled = false;
    dom.toggleRevealCards.checked = Boolean(cs.reveal_all_cards);
    dom.btnStepTurn.disabled = !cs.hand_in_progress || Boolean(cs.game_over);
    dom.btnAutoplay.disabled = Boolean(cs.game_over);
    dom.btnSpectatorNextHand.textContent = cs.game_over
      ? "Table Results / New Game"
      : "Next Hand";
    dom.btnSpectatorNextHand.classList.toggle("hidden", cs.hand_in_progress);
    dom.btnAutoplay.textContent = state.autoplayActive ? "Autoplay: Pause" : "Autoplay: Play";
  }

  function renderSpectatorHud(cs) {
    const isSpectator = cs.mode === "spectator";
    dom.botPolicyHud.classList.toggle("hidden", !isSpectator);
    if (!isSpectator) return;

    const hud = cs.hud;
    if (!hud) {
      dom.hudCriticValue.textContent = "V(s): --";
      dom.hudActorInfo.textContent = "Hand complete";
      dom.hudLastAction.textContent = "";
      dom.hudProbBars.innerHTML = "";
      return;
    }

    const vStr =
      typeof hud.value_estimate === "number"
        ? `V(s): ${hud.value_estimate >= 0 ? "+" : ""}${hud.value_estimate.toFixed(2)} BB`
        : "V(s): N/A";
    dom.hudCriticValue.textContent = vStr;
    dom.hudActorInfo.textContent = `${hud.player_id} (${hud.policy_name}) • ${hud.street}`;

    const lastStep = hud.last_step;
    if (lastStep) {
      dom.hudLastAction.textContent = `Last: ${lastStep.player_id} -> ${lastStep.applied_kind} (${lastStep.chosen_action_name})`;
    } else {
      dom.hudLastAction.textContent = "";
    }

    dom.hudProbBars.innerHTML = "";
    const probs = Array.isArray(hud.action_probs) ? hud.action_probs : [0, 0, 0, 0, 0, 0];
    const mask = Array.isArray(hud.action_mask) ? hud.action_mask : [true, true, true, true, true, true];
    const chosenIdx =
      lastStep && lastStep.actor_seat === hud.actor_seat && lastStep.street === hud.street
        ? lastStep.chosen_action
        : -1;

    ACTION_LABELS.forEach((label, idx) => {
      const row = document.createElement("div");
      row.className = "hud-bar-row";
      if (!mask[idx]) row.classList.add("is-masked");
      if (chosenIdx === idx) row.classList.add("is-chosen");

      const lbl = document.createElement("span");
      lbl.className = "hud-bar-label";
      lbl.textContent = label;

      const track = document.createElement("div");
      track.className = "hud-bar-track";
      const fill = document.createElement("div");
      fill.className = "hud-bar-fill";
      const pct = Math.max(0, Math.min(100, (probs[idx] || 0) * 100));
      fill.style.width = `${pct.toFixed(1)}%`;
      track.appendChild(fill);

      const pctEl = document.createElement("span");
      pctEl.className = "hud-bar-pct";
      pctEl.textContent = `${pct.toFixed(1)}%`;

      row.appendChild(lbl);
      row.appendChild(track);
      row.appendChild(pctEl);
      dom.hudProbBars.appendChild(row);
    });
  }

  function formatActionText(entry, bb) {
    const actor = entry.is_human
      ? `Hero (S${entry.seat})`
      : (entry.display_name || entry.player_id);
    const timeoutTag = entry.source === "shot_clock_timeout" ? " [TIMEOUT]" : "";
    let verb = entry.kind;
    if (entry.kind === "fold") verb = "folds";
    else if (entry.kind === "check") verb = "checks";
    else if (entry.kind === "call") verb = `calls ${formatAmount(entry.chip_delta, bb)}`;
    else if (entry.kind === "bet") verb = `bets ${formatAmount(entry.street_total, bb)}`;
    else if (entry.kind === "raise") verb = `raises to ${formatAmount(entry.street_total, bb)}`;
    else if (entry.kind === "all_in") verb = `all-in ${formatAmount(entry.street_total, bb)}`;
    return `${actor}${timeoutTag} ${verb}`;
  }

  function renderHistory(cs) {
    const entries = Array.isArray(cs.action_history) ? cs.action_history : [];
    dom.historyCount.textContent = `${entries.length} action${entries.length === 1 ? "" : "s"}`;
    dom.handHistoryLog.innerHTML = "";

    let lastStreet = null;
    entries.forEach((entry) => {
      if (entry.street !== lastStreet) {
        lastStreet = entry.street;
        const hdr = document.createElement("div");
        hdr.className = "history-street-header";
        hdr.textContent = entry.street;
        dom.handHistoryLog.appendChild(hdr);
      }

      const row = document.createElement("div");
      row.className = "history-entry";
      if (entry.is_human) row.classList.add("is-human");
      if (entry.source === "shot_clock_timeout") row.classList.add("is-timeout");

      const left = document.createElement("span");
      left.textContent = formatActionText(entry, cs.bb);

      const right = document.createElement("span");
      right.className = "history-pot";
      right.textContent = `Pot ${formatAmount(entry.pot_after, cs.bb)}`;

      row.appendChild(left);
      row.appendChild(right);
      dom.handHistoryLog.appendChild(row);
    });

    if (entries.length !== state.lastHistoryCount) {
      state.lastHistoryCount = entries.length;
      dom.handHistoryLog.scrollTop = dom.handHistoryLog.scrollHeight;
    }
  }

  function computeWinnerKey(cs) {
    if (!cs || !cs.game_over || !cs.table_winner) return null;
    const tw = cs.table_winner;
    return `${cs.session_id}:${tw.total_hands}:${tw.seat_idx}`;
  }

  function renderWinnerModal(cs) {
    if (!cs || !cs.game_over || !cs.table_winner) {
      dom.winnerModal.classList.add("hidden");
      return;
    }

    const tw = cs.table_winner;
    dom.winnerHeadline.textContent = tw.is_human
      ? "Hero Wins the Table!"
      : `${tw.player_id} Wins the Table!`;

    dom.winnerDetails.innerHTML = "";
    const statsRow = document.createElement("div");
    statsRow.className = "winner-stats-row";

    const handsCard = document.createElement("div");
    handsCard.className = "winner-stat-card";
    const handsLbl = document.createElement("span");
    handsLbl.className = "winner-stat-label";
    handsLbl.textContent = "Hands Played";
    const handsVal = document.createElement("span");
    handsVal.className = "winner-stat-value";
    handsVal.textContent = `Completed in ${tw.total_hands} hands`;
    handsCard.appendChild(handsLbl);
    handsCard.appendChild(handsVal);

    const stackCard = document.createElement("div");
    stackCard.className = "winner-stat-card";
    const stackLbl = document.createElement("span");
    stackLbl.className = "winner-stat-label";
    stackLbl.textContent = "Final Stack";
    const stackVal = document.createElement("span");
    stackVal.className = "winner-stat-value";
    stackVal.textContent = formatAmount(tw.final_stack, cs.bb);
    stackCard.appendChild(stackLbl);
    stackCard.appendChild(stackVal);

    statsRow.appendChild(handsCard);
    statsRow.appendChild(stackCard);
    dom.winnerDetails.appendChild(statsRow);

    if (tw.hero_eliminated_hand && !tw.is_human) {
      const elimNote = document.createElement("div");
      elimNote.className = "winner-elimination-note";
      const simCount = tw.simulated_bot_hands || 0;
      elimNote.textContent = `You were eliminated on Hand #${tw.hero_eliminated_hand} \u2022 ${simCount} remaining bot hands simulated`;
      dom.winnerDetails.appendChild(elimNote);
    }

    const key = computeWinnerKey(cs);
    if (key && state.winnerModalDismissedKey !== key) {
      dom.winnerModalError.classList.add("hidden");
      dom.winnerModal.classList.remove("hidden");
    }
  }

  function dismissWinnerModal() {
    const key = computeWinnerKey(state.clientState);
    if (key) {
      state.winnerModalDismissedKey = key;
    }
    dom.winnerModal.classList.add("hidden");
  }

  function renderTournamentTopBar(cs, view) {
    dom.appShell.classList.toggle("benchmark-mode", Boolean(state.urlBenchmarkMode));
    const bs = cs.benchmark_settings || {};
    const deckStyle =
      bs.card_style === "four_color"
        ? "4color"
        : bs.card_style === "two_color"
          ? "2color"
          : state.uiPrefs.deckStyle || "2color";
    dom.appShell.classList.toggle("deck-4color", deckStyle === "4color");
    dom.appShell.classList.toggle("deck-2color", deckStyle !== "4color");
    dom.deckStyleLabel.textContent = deckStyle === "4color" ? "4-Color" : "2-Color";

    const isTournSpec = cs.mode === "tournament_spectator";
    const hotkeysPref =
      typeof bs.hotkeys_enabled === "boolean"
        ? bs.hotkeys_enabled
        : Boolean(state.uiPrefs.hotkeysEnabled);
    const confirmAllinPref =
      typeof bs.confirm_allin_modal === "boolean"
        ? bs.confirm_allin_modal
        : Boolean(state.uiPrefs.confirmAllinModal);

    dom.appShell.classList.toggle("hide-hotkeys", !hotkeysPref);
    dom.hotkeysLabel.textContent = hotkeysPref ? "ON" : "OFF";
    dom.confirmAllinLabel.textContent = confirmAllinPref ? "ON" : "OFF";

    dom.toggleHotkeys.classList.toggle("hidden", isTournSpec);
    dom.toggleConfirmAllin.classList.toggle("hidden", isTournSpec);

    dom.modeBadge.textContent = isTournSpec ? "TOURN. SPEC" : "TOURNAMENT";
    dom.modeBadge.className = "badge badge-mode mode-" + cs.mode;
    dom.handBadge.textContent = `Round ${cs.round_number} \u2022 T${cs.viewed_table_id + 1}`;
    dom.streetBadge.textContent = (view.street && view.street.name) || "PREFLOP";
    dom.blindsBadge.textContent =
      `${view.sb} / ${view.bb}` + (view.ante ? ` (${view.ante} BBA)` : "");
    dom.unitsLabel.textContent = state.unitMode === "bb" ? "BB" : "Chips";
  }

  function getNavigableTournamentTables(cs) {
    const tables = Array.isArray(cs && cs.tables_overview) ? cs.tables_overview : [];
    return tables.filter((tbl) => !(tbl.num_seated === 0 && tbl.table_id !== cs.viewed_table_id));
  }

  function renderTournamentStrip(cs) {
    dom.tournamentStrip.classList.remove("hidden");
    const bl = cs.blind_level || {};
    const ri = cs.rebuy_info || {};
    const pp = cs.prize_pool || {};
    const standings = Array.isArray(cs.standings) ? cs.standings : [];
    const activeCount = standings.filter((r) => r.active).length;

    dom.tournRoundPill.textContent = `Round ${cs.round_number}`;
    const anteTxt = bl.ante ? ` (${bl.ante} BBA)` : "";
    dom.tournLevelPill.textContent =
      `Lvl ${bl.level} \u2022 ${bl.sb}/${bl.bb}${anteTxt} \u2022 ${bl.hands_remaining_in_level} left`;

    dom.tournRebuyPill.classList.remove("is-open", "is-closed");
    if (ri.rebuy_max_level === 0) {
      dom.tournRebuyPill.textContent = "No Re-buys";
      dom.tournRebuyPill.classList.add("is-closed");
    } else if (ri.is_open) {
      dom.tournRebuyPill.textContent = `Re-buys Open (thru Lvl ${ri.rebuy_max_level})`;
      dom.tournRebuyPill.classList.add("is-open");
    } else {
      dom.tournRebuyPill.textContent = "Re-buys Closed";
      dom.tournRebuyPill.classList.add("is-closed");
    }

    dom.tournPlayersPill.textContent =
      `${activeCount} / ${pp.total_entries || standings.length} Active \u2022 ${ri.total_rebuys || 0} Re-buys`;

    const payouts = Array.isArray(pp.place_payouts) ? pp.place_payouts : [];
    const topStr = payouts.slice(0, 3).map((amt, i) => `${i + 1}:${amt}`).join(" ");
    dom.tournPoolPill.textContent =
      `Pool: ${Number(pp.total_prize_pool || 0).toLocaleString("en-US")}` +
      (topStr ? ` (${topStr})` : "");

    const activeTables = getNavigableTournamentTables(cs);
    const navDisabled = activeTables.length <= 1;
    if (dom.btnPrevTable) dom.btnPrevTable.disabled = navDisabled;
    if (dom.btnNextTable) dom.btnNextTable.disabled = navDisabled;

    dom.tournTablePills.innerHTML = "";
    activeTables.forEach((tbl) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "tourn-table-tab";
      btn.dataset.testid = `tourn-table-tab-${tbl.table_id}`;
      if (tbl.table_id === cs.viewed_table_id) btn.classList.add("is-active");
      if (tbl.is_final_table) btn.classList.add("is-final");

      const lbl = document.createElement("span");
      lbl.textContent = `Table ${tbl.table_id + 1} (${tbl.num_seated})`;
      btn.appendChild(lbl);

      if (tbl.is_final_table) {
        const ft = document.createElement("span");
        ft.className = "tourn-table-ft-badge";
        ft.textContent = "Final Table";
        btn.appendChild(ft);
      }
      if (tbl.has_human) {
        const you = document.createElement("span");
        you.className = "tourn-table-you-badge";
        you.textContent = "YOU";
        btn.appendChild(you);
      }
      btn.addEventListener("click", () => handleSelectTournamentTable(tbl.table_id));
      dom.tournTablePills.appendChild(btn);
    });
  }

  function renderTournamentBanners(cs, view) {
    const hs = cs.human_status || {};
    const isPeeking =
      cs.mode === "tournament" &&
      hs.active &&
      hs.table_id !== null &&
      cs.viewed_table_id !== hs.table_id;

    dom.tournPeekBanner.classList.toggle("hidden", !isPeeking);
    if (isPeeking) {
      const urgent = cs.status === "in_round";
      dom.tournPeekBanner.classList.toggle("is-urgent", urgent);
      dom.tournPeekText.textContent = urgent
        ? `Peeking Table ${cs.viewed_table_id + 1} \u2014 Your Turn at Table ${hs.table_id + 1}!`
        : `Peeking Table ${cs.viewed_table_id + 1} \u2014 Your seat is on Table ${hs.table_id + 1}`;
      dom.btnReturnMyTable.textContent = `Return to My Table (Table ${hs.table_id + 1})`;
    }

    const mv = cs.latest_human_move;
    const showTransfer = Boolean(
      mv && state.lastHumanMoveKey && state.dismissedMoveKey !== state.lastHumanMoveKey
    );
    dom.tournTransferBanner.classList.toggle("hidden", !showTransfer);
    if (showTransfer && mv) {
      const stkStr = formatAmount(mv.stack, view.bb || 100);
      if (mv.reason === "rebuy") {
        dom.tournTransferText.textContent =
          `Re-buy Seated: Placed at Table ${mv.to_table_id + 1}, Seat ${mv.to_seat} (Stack: ${stkStr})`;
      } else {
        dom.tournTransferText.textContent =
          `Table Break / Rebalance: Moved from Table ${mv.from_table_id + 1} (Seat ${mv.from_seat}) to Table ${mv.to_table_id + 1}, Seat ${mv.to_seat} (Stack: ${stkStr})`;
      }
    }

    const showPostBust = Boolean(
      cs.mode === "tournament" && hs.eliminated && cs.status !== "completed"
    );
    dom.tournPostbustBanner.classList.toggle("hidden", !showPostBust);
    if (showPostBust) {
      dom.tournPostbustText.textContent =
        `Eliminated (Round ${cs.round_number}) \u2014 Spectating Remaining Tables`;
      dom.btnStripNextRound.classList.toggle("hidden", cs.status !== "round_complete");
    }

    const anyVisible = isPeeking || showTransfer || showPostBust;
    dom.tournBanners.classList.toggle("hidden", !anyVisible);
  }

  function renderTournamentStandings(cs) {
    dom.tournamentStandingsPanel.classList.remove("hidden");
    const pp = cs.prize_pool || {};
    const payouts = Array.isArray(pp.place_payouts) ? pp.place_payouts : [];
    dom.tournPayoutsSummary.textContent =
      payouts.length > 0 ? `Top ${payouts.length} Paid` : "";
    dom.btnToggleStandings.textContent = state.standingsCollapsed ? "Show" : "Hide";
    dom.tournStandingsBody.classList.toggle("hidden", state.standingsCollapsed);
    if (state.standingsCollapsed) return;

    dom.tournStandingsBody.innerHTML = "";
    const standings = Array.isArray(cs.standings) ? cs.standings : [];
    const viewBb = (cs.viewed_table && cs.viewed_table.bb) || 100;

    standings.forEach((row) => {
      const el = document.createElement("div");
      el.className = "tourn-standing-row";
      if (row.is_human) el.classList.add("is-human");
      if (!row.active) el.classList.add("is-busted");

      const placeEl = document.createElement("span");
      placeEl.className = "tourn-standing-place";
      placeEl.textContent = row.tied ? `T-${row.place}` : `#${row.place}`;

      const nameEl = document.createElement("span");
      nameEl.className = "tourn-standing-name";
      nameEl.textContent = row.is_human ? "Hero" : (row.display_name || row.player_id);

      const metaEl = document.createElement("span");
      metaEl.className = "tourn-standing-meta";
      const rbTag = row.rebuys_used > 0 ? ` ${row.rebuys_used}R` : "";
      if (row.active && row.table_id !== null) {
        metaEl.textContent = `T${row.table_id + 1}${rbTag}`;
      } else if (row.eliminated_round) {
        metaEl.textContent = `Out R${row.eliminated_round}`;
      } else {
        metaEl.textContent = "Wait";
      }

      const stkEl = document.createElement("span");
      stkEl.className = "tourn-standing-stack";
      if (cs.status === "completed" && row.payout > 0) {
        stkEl.textContent = `+$${row.payout}`;
      } else if (row.active) {
        stkEl.textContent = formatAmount(row.stack, viewBb);
      } else {
        stkEl.textContent = row.payout > 0 ? `$${row.payout}` : "Bust";
      }

      el.appendChild(placeEl);
      el.appendChild(nameEl);
      el.appendChild(metaEl);
      el.appendChild(stkEl);
      dom.tournStandingsBody.appendChild(el);
    });
  }

  function renderTournamentControls(cs, view) {
    const isTournSpec = cs.mode === "tournament_spectator";
    dom.actionControls.classList.toggle("hidden", isTournSpec);
    dom.spectatorControls.classList.toggle("hidden", !isTournSpec);

    if (isTournSpec) {
      renderSpectatorControls(cs);
      return;
    }

    const legal = view.legal_actions;
    const isHumanTurn = Boolean(
      cs.status === "in_round" &&
        view.hand_in_progress &&
        legal &&
        legal.actor_seat === view.human_seat
    );
    const mask = legal ? legal.action_mask : [false, false, false, false, false, false];
    const buckets = (legal && legal.bucket_targets) || {};

    setButtonDisabled(dom.btnFold, !isHumanTurn || !mask[0]);
    setButtonDisabled(dom.btnCheckCall, !isHumanTurn || !mask[1]);
    setButtonDisabled(dom.btnBet33, !isHumanTurn || !mask[2]);
    setButtonDisabled(dom.btnBet75, !isHumanTurn || !mask[3]);
    setButtonDisabled(dom.btnBetPot, !isHumanTurn || !mask[4]);
    setButtonDisabled(dom.btnAllIn, !isHumanTurn || !mask[5]);

    if (isHumanTurn && legal) {
      dom.checkCallLabel.textContent =
        legal.cost_to_call > 0
          ? `Call ${formatAmount(legal.call_delta, view.bb)}`
          : "Check";
    } else {
      dom.checkCallLabel.textContent = "Check / Call";
    }

    dom.bet33Val.textContent = mask[2] && buckets["2"] !== undefined ? formatAmount(buckets["2"], view.bb) : "";
    dom.bet75Val.textContent = mask[3] && buckets["3"] !== undefined ? formatAmount(buckets["3"], view.bb) : "";
    dom.betPotVal.textContent = mask[4] && buckets["4"] !== undefined ? formatAmount(buckets["4"], view.bb) : "";
    dom.allInVal.textContent = mask[5] && buckets["5"] !== undefined ? formatAmount(buckets["5"], view.bb) : "";

    const canRaise = Boolean(isHumanTurn && legal && legal.can_raise_open);
    dom.betSlider.disabled = !canRaise;
    dom.betInput.disabled = !canRaise;
    setButtonDisabled(dom.btnRaiseSubmit, !canRaise);

    if (canRaise && legal) {
      const rangeKey = `t:${cs.tournament_id}:${cs.round_number}:${cs.state_version}:${legal.min_raise_to}:${legal.max_raise_to}`;
      dom.betSlider.min = String(legal.min_raise_to);
      dom.betSlider.max = String(legal.max_raise_to);
      dom.betInput.min = String(legal.min_raise_to);
      dom.betInput.max = String(legal.max_raise_to);
      if (state.lastBetRangeKey !== rangeKey) {
        state.lastBetRangeKey = rangeKey;
        dom.betSlider.value = String(legal.min_raise_to);
        dom.betInput.value = String(legal.min_raise_to);
      }
      updateRaiseButtonText();
    } else {
      state.lastBetRangeKey = null;
      dom.betSlider.min = "0";
      dom.betSlider.max = "0";
      dom.betSlider.value = "0";
      dom.betInput.min = "0";
      dom.betInput.max = "0";
      dom.betInput.value = "0";
      dom.btnRaiseSubmit.textContent = "Raise To";
    }

    const hs = cs.human_status || {};
    if (cs.status === "completed") {
      dom.btnNextHand.classList.remove("hidden");
      dom.btnNextHand.textContent = "Tournament Results";
      const ch = cs.champion;
      const chName = ch ? (ch.is_human ? "Hero" : ch.display_name) : "Winner";
      setStatusMessage(`Tournament Complete \u2014 ${chName} Wins!`);
    } else if (cs.status === "round_complete") {
      dom.btnNextHand.classList.remove("hidden");
      dom.btnNextHand.textContent = "Next Round";
      setStatusMessage(
        cs.last_timeout_applied
          ? `Round ${cs.round_number} Complete (Timeout)`
          : `Round ${cs.round_number} Complete`
      );
    } else if (cs.status === "awaiting_human_rebuy") {
      dom.btnNextHand.classList.add("hidden");
      setStatusMessage("Re-buy Decision Required");
    } else {
      dom.btnNextHand.classList.add("hidden");
      if (isHumanTurn) {
        setStatusMessage("Your Turn");
      } else if (hs.active && cs.viewed_table_id !== hs.table_id) {
        setStatusMessage(`Peeking Table ${cs.viewed_table_id + 1}`);
      } else {
        setStatusMessage("Bots Acting...");
      }
    }

    const sc = cs.shot_clock || {};
    const showClock = Boolean(
      isHumanTurn && sc.enabled && sc.duration_sec > 0 && state.shotClockRemainingSnapshotMs !== null
    );
    dom.shotClockWrap.classList.toggle("hidden", !showClock);
    updateShotClockLoop(showClock);
  }

  function renderTournamentModals(cs) {
    // 1. Re-buy Modal
    const showRebuy = cs.status === "awaiting_human_rebuy";
    dom.tournamentRebuyModal.classList.toggle("hidden", !showRebuy);
    if (showRebuy) {
      const ri = cs.rebuy_info || {};
      const bl = cs.blind_level || {};
      const maxTxt = ri.human_unlimited_rebuys ? "Unlimited" : String(ri.max_rebuys_per_player);
      dom.tournRebuySummary.textContent =
        `You busted in Round ${cs.round_number}. Would you like to re-buy into the tournament?`;
      dom.tournRebuyMeta.textContent =
        `Blinds: ${bl.sb}/${bl.bb} (${bl.ante} BBA) \u2022 Re-buys Used: ${ri.human_rebuys_used} / ${maxTxt} \u2022 Cutoff: Lvl ${ri.rebuy_max_level}`;
    }

    // 2. Post-Bust Choice Modal (shown once upon human elimination)
    const hs = cs.human_status || {};
    const canShowBustChoice = Boolean(
      cs.mode === "tournament" && hs.eliminated && cs.status !== "completed"
    );
    if (!canShowBustChoice) {
      dom.tournamentBustModal.classList.add("hidden");
    } else if (state.bustModalShownForTid !== cs.tournament_id) {
      state.bustModalShownForTid = cs.tournament_id;
      dom.tournBustError.classList.add("hidden");
      dom.tournBustSummary.textContent =
        `You were eliminated in Round ${cs.round_number}. Choose to spectate the remaining tables or simulate straight to the finish.`;
      dom.tournamentBustModal.classList.remove("hidden");
    }

    // 3. Final Tournament Results Modal
    if (cs.status !== "completed") {
      dom.tournamentResultsModal.classList.add("hidden");
      return;
    }

    const ch = cs.champion;
    if (ch) {
      dom.tournChampionHeadline.textContent = ch.is_human
        ? "Hero Wins the Tournament!"
        : `${ch.display_name} Wins the Tournament!`;
    } else {
      dom.tournChampionHeadline.textContent = "Tournament Complete!";
    }

    dom.tournHumanSummary.innerHTML = "";
    const pp = cs.prize_pool || {};
    const row = document.createElement("div");
    row.className = "winner-stats-row";

    const cardA = document.createElement("div");
    cardA.className = "winner-stat-card";
    const lblA = document.createElement("span");
    lblA.className = "winner-stat-label";
    lblA.textContent = hs.is_present ? "Your Final Place & Payout" : "Total Prize Pool";
    const valA = document.createElement("span");
    valA.className = "winner-stat-value";
    if (hs.is_present) {
      const hRow = (cs.standings || []).find((r) => r.is_human);
      const pTxt = hRow && hRow.tied ? `T-${hs.finish_place}` : `#${hs.finish_place || "-"}`;
      const net = hRow ? hRow.net_profit : 0;
      const netStr = `${net >= 0 ? "+" : ""}${net}`;
      valA.textContent = `${pTxt} \u2022 Prize $${hs.payout} (Net ${netStr})`;
    } else {
      valA.textContent = `$${pp.total_prize_pool || 0} (${pp.total_entries || 0} entries)`;
    }
    cardA.appendChild(lblA);
    cardA.appendChild(valA);

    const cardB = document.createElement("div");
    cardB.className = "winner-stat-card";
    const lblB = document.createElement("span");
    lblB.className = "winner-stat-label";
    lblB.textContent = "Rounds & Champion Prize";
    const valB = document.createElement("span");
    valB.className = "winner-stat-value";
    valB.textContent = `${cs.round_number} Rounds \u2022 Champ $${ch ? ch.payout : 0}`;
    cardB.appendChild(lblB);
    cardB.appendChild(valB);

    row.appendChild(cardA);
    row.appendChild(cardB);
    dom.tournHumanSummary.appendChild(row);

    dom.tournResultsTbody.innerHTML = "";
    (cs.standings || []).forEach((r) => {
      const tr = document.createElement("tr");
      if (r.is_human) tr.classList.add("is-human-row");

      const placeTxt = r.tied ? `T-${r.place}-${r.place_end}` : `#${r.place}`;
      const statusTxt = r.eliminated_round ? `Out R${r.eliminated_round}` : "Champion";
      const netTxt = `${r.net_profit >= 0 ? "+" : ""}${r.net_profit}`;
      const netCls = r.net_profit >= 0 ? "tourn-net-pos" : "tourn-net-neg";

      [
        placeTxt,
        r.is_human ? "Hero" : (r.display_name || r.player_id),
        `${r.buy_ins} (${r.rebuys_used}R)`,
        statusTxt,
        `$${r.payout}`,
      ].forEach((txt) => {
        const td = document.createElement("td");
        td.textContent = txt;
        tr.appendChild(td);
      });
      const netTd = document.createElement("td");
      netTd.className = netCls;
      netTd.textContent = netTxt;
      tr.appendChild(netTd);

      dom.tournResultsTbody.appendChild(tr);
    });

    if (state.tournResultsDismissedKey !== cs.tournament_id) {
      dom.tournResultsError.classList.add("hidden");
      dom.tournamentResultsModal.classList.remove("hidden");
    }
  }

  function renderAll() {
    const cs = state.clientState;
    if (!cs) return;
    if (cs.session_kind === "tournament") {
      dom.winnerModal.classList.add("hidden");
      dom.botPolicyHud.classList.add("hidden");
      const view = cs.viewed_table || {};
      renderTournamentTopBar(cs, view);
      renderTournamentStrip(cs);
      renderTournamentBanners(cs, view);
      renderBoardAndPot(view);
      renderSeats(view);
      renderTournamentControls(cs, view);
      renderTournamentStandings(cs);
      renderHistory(view);
      renderTournamentModals(cs);
      return;
    }

    dom.tournamentStrip.classList.add("hidden");
    dom.tournBanners.classList.add("hidden");
    dom.tournamentStandingsPanel.classList.add("hidden");
    dom.tournamentRebuyModal.classList.add("hidden");
    dom.tournamentBustModal.classList.add("hidden");
    dom.tournamentResultsModal.classList.add("hidden");

    renderTopBar(cs);
    renderBoardAndPot(cs);
    renderSeats(cs);
    renderActionControls(cs);
    renderSpectatorHud(cs);
    renderHistory(cs);
    renderWinnerModal(cs);
  }

  async function refreshState() {
    if (!state.seatToken) return;
    try {
      if (state.sessionKind === "tournament" && state.tournamentId) {
        const next = await apiRequest(
          `/api/tournaments/${encodeURIComponent(state.tournamentId)}/state`
        );
        applyClientState(next);
      } else if (state.sessionId) {
        const next = await apiRequest(
          `/api/sessions/${encodeURIComponent(state.sessionId)}/state`
        );
        applyClientState(next);
      }
    } catch (_err) {
      // ignore transient poll error
    }
  }

  async function submitAction(payload) {
    if (!state.seatToken || state.busyRequest) return;
    const isTourn = state.sessionKind === "tournament";
    const activeId = isTourn ? state.tournamentId : state.sessionId;
    if (!activeId) return;
    const path = isTourn
      ? `/api/tournaments/${encodeURIComponent(activeId)}/action`
      : `/api/sessions/${encodeURIComponent(activeId)}/action`;
    state.busyRequest = true;
    try {
      const res = await apiRequest(path, {
        method: "POST",
        body: payload,
      });
      if (res && res.state) {
        applyClientState(res.state);
      }
    } catch (err) {
      setStatusMessage(err.message || "Action rejected", true);
    } finally {
      state.busyRequest = false;
    }
  }

  function maybeConfirmAndSubmit(payload, confirmLabel) {
    const cs = state.clientState;
    const confirmEnabled =
      cs && cs.session_kind === "tournament"
        ? Boolean(state.uiPrefs.confirmAllinModal)
        : Boolean(cs && cs.benchmark_settings && cs.benchmark_settings.confirm_allin_modal);
    if (confirmEnabled) {
      state.pendingAllInPayload = payload;
      dom.confirmAllinMessage.textContent = confirmLabel;
      dom.confirmAllinModal.classList.remove("hidden");
      return;
    }
    submitAction(payload);
  }

  function activeLegalActions(cs) {
    if (!cs) return null;
    if (cs.session_kind === "tournament") {
      return cs.status === "in_round" && cs.viewed_table && cs.viewed_table.hand_in_progress
        ? cs.viewed_table.legal_actions
        : null;
    }
    return cs.hand_in_progress ? cs.legal_actions : null;
  }

  function activeBb(cs) {
    if (!cs) return 100;
    if (cs.session_kind === "tournament") {
      return (cs.viewed_table && cs.viewed_table.bb) || 100;
    }
    return cs.bb || 100;
  }

  function handleDiscreteClick(actionIdx) {
    const cs = state.clientState;
    const legal = activeLegalActions(cs);
    if (!legal || !legal.action_mask[actionIdx]) return;
    const bb = activeBb(cs);

    if (actionIdx === 5) {
      const target = legal.bucket_targets["5"] || legal.max_raise_to;
      maybeConfirmAndSubmit(
        { discrete_action: 5 },
        `Commit All-In to ${formatAmount(target, bb)}?`
      );
      return;
    }
    submitAction({ discrete_action: actionIdx });
  }

  async function handleRaiseSubmit() {
    const cs = state.clientState;
    const legal = activeLegalActions(cs);
    if (!legal || !legal.can_raise_open) return;
    const bb = activeBb(cs);

    const rawStr = String(dom.betInput.value).trim();
    const parsed = Number(rawStr);
    const isInt = rawStr !== "" && Number.isInteger(parsed);
    if (!isInt || parsed < legal.min_raise_to || parsed > legal.max_raise_to) {
      setStatusMessage(
        `Invalid bet (${legal.min_raise_to}..${legal.max_raise_to})`,
        true
      );
      await sendUiEvent({
        event_type: "invalid_bet_input",
        details: {
          raw_value: rawStr,
          min_raise_to: legal.min_raise_to,
          max_raise_to: legal.max_raise_to,
        },
      });
      return;
    }

    if (parsed === legal.max_raise_to) {
      maybeConfirmAndSubmit(
        { kind: "raise_to", raise_to: parsed },
        `Commit All-In to ${formatAmount(parsed, bb)}?`
      );
      return;
    }
    submitAction({ kind: "raise_to", raise_to: parsed });
  }

  async function handleNextHand() {
    if (!state.seatToken || state.busyRequest) return;
    if (state.sessionKind === "tournament" && state.tournamentId) {
      const cs = state.clientState;
      if (cs && cs.status === "completed") {
        state.tournResultsDismissedKey = null;
        renderTournamentModals(cs);
        dom.tournamentResultsModal.classList.remove("hidden");
        return;
      }
      state.busyRequest = true;
      try {
        const res = await apiRequest(
          `/api/tournaments/${encodeURIComponent(state.tournamentId)}/next_round`,
          { method: "POST" }
        );
        if (res && res.state) applyClientState(res.state);
      } catch (err) {
        setStatusMessage(err.message || "Unable to start next round", true);
      } finally {
        state.busyRequest = false;
      }
      return;
    }

    if (!state.sessionId) return;
    if (state.clientState && state.clientState.game_over) {
      state.winnerModalDismissedKey = null;
      renderWinnerModal(state.clientState);
      dom.winnerModal.classList.remove("hidden");
      return;
    }
    state.busyRequest = true;
    try {
      const res = await apiRequest(
        `/api/sessions/${encodeURIComponent(state.sessionId)}/next_hand`,
        { method: "POST" }
      );
      if (res && res.state) {
        applyClientState(res.state);
      }
    } catch (err) {
      setStatusMessage(err.message || "Unable to start next hand", true);
    } finally {
      state.busyRequest = false;
    }
  }

  async function handleDownloadHandHistory() {
    if (!state.sessionId || !state.seatToken || state.busyRequest) return;
    dom.winnerModalError.classList.add("hidden");
    state.busyRequest = true;
    try {
      const resp = await fetch(
        `/api/sessions/${encodeURIComponent(state.sessionId)}/hand_history?format=txt`,
        {
          method: "GET",
          headers: { "X-Seat-Token": state.seatToken },
        }
      );
      if (!resp.ok) {
        throw new Error(`Download failed (HTTP ${resp.status})`);
      }
      const text = await resp.text();
      const cs = state.clientState;
      const totalHands =
        (cs && cs.table_winner && cs.table_winner.total_hands) ||
        (cs && cs.completed_hands_count) ||
        (cs && cs.hand_number) ||
        0;
      const filename = `pokerguac_hands_${state.sessionId.slice(0, 8)}_${totalHands}hands.txt`;
      const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
      const blobUrl = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = blobUrl;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      URL.revokeObjectURL(blobUrl);
    } catch (err) {
      dom.winnerModalError.textContent = err.message || "Failed to download hand history";
      dom.winnerModalError.classList.remove("hidden");
    } finally {
      state.busyRequest = false;
    }
  }

  async function handleRefreshGame() {
    if (!state.sessionId || !state.seatToken || state.busyRequest) return;
    dom.winnerModalError.classList.add("hidden");
    state.busyRequest = true;
    try {
      const res = await apiRequest(
        `/api/sessions/${encodeURIComponent(state.sessionId)}/restart`,
        { method: "POST" }
      );
      dom.winnerModal.classList.add("hidden");
      state.winnerModalDismissedKey = null;
      state.lastBetRangeKey = null;
      state.lastHistoryCount = -1;
      if (res && res.state) {
        applyClientState(res.state);
      }
    } catch (err) {
      dom.winnerModalError.textContent = err.message || "Failed to restart game";
      dom.winnerModalError.classList.remove("hidden");
    } finally {
      state.busyRequest = false;
    }
  }

  async function handleSpectatorStep() {
    if (!state.seatToken || state.busyRequest) return;
    if (state.sessionKind === "tournament" && state.tournamentId) {
      state.busyRequest = true;
      try {
        const cs = state.clientState;
        const viewTid =
          cs && cs.viewed_table && cs.viewed_table.hand_in_progress
            ? cs.viewed_table.table_id
            : null;
        const res = await apiRequest(
          `/api/tournaments/${encodeURIComponent(state.tournamentId)}/step`,
          { method: "POST", body: { table_id: viewTid } }
        );
        if (res && res.state) applyClientState(res.state);
      } catch (err) {
        setStatusMessage(err.message || "Step failed", true);
        stopAutoplay();
      } finally {
        state.busyRequest = false;
      }
      return;
    }

    if (!state.sessionId) return;
    state.busyRequest = true;
    try {
      const res = await apiRequest(
        `/api/sessions/${encodeURIComponent(state.sessionId)}/step`,
        { method: "POST" }
      );
      if (res && res.state) {
        applyClientState(res.state);
      }
    } catch (err) {
      setStatusMessage(err.message || "Step failed", true);
      stopAutoplay();
    } finally {
      state.busyRequest = false;
    }
  }

  function stopAutoplay() {
    state.autoplayActive = false;
    if (state.autoplayTimer) {
      clearTimeout(state.autoplayTimer);
      state.autoplayTimer = null;
    }
    if (state.clientState) {
      renderSpectatorControls(state.clientState);
    }
  }

  async function autoplayTick() {
    if (!state.autoplayActive || !state.clientState) return;
    const cs = state.clientState;
    if (cs.session_kind === "tournament") {
      if (cs.status === "completed") {
        stopAutoplay();
        return;
      }
      if (cs.status === "in_round") {
        await handleSpectatorStep();
      } else if (cs.status === "round_complete") {
        await handleNextHand();
      }
      if (!state.autoplayActive || (state.clientState && state.clientState.status === "completed")) {
        stopAutoplay();
        return;
      }
      const delay = Number(dom.autoplaySpeed.value) || 500;
      const waitMs =
        state.clientState && state.clientState.status !== "in_round"
          ? Math.max(delay, 900)
          : delay;
      state.autoplayTimer = setTimeout(autoplayTick, waitMs);
      return;
    }

    if (cs.game_over) {
      stopAutoplay();
      return;
    }
    if (cs.hand_in_progress) {
      await handleSpectatorStep();
    } else {
      await handleNextHand();
    }
    if (!state.autoplayActive || (state.clientState && state.clientState.game_over)) {
      stopAutoplay();
      return;
    }
    const delay = Number(dom.autoplaySpeed.value) || 500;
    const waitMs = state.clientState && !state.clientState.hand_in_progress ? Math.max(delay, 900) : delay;
    state.autoplayTimer = setTimeout(autoplayTick, waitMs);
  }

  function toggleAutoplay() {
    const cs = state.clientState;
    if (cs && ((cs.session_kind === "tournament" && cs.status === "completed") || cs.game_over)) {
      stopAutoplay();
      return;
    }
    if (state.autoplayActive) {
      stopAutoplay();
    } else {
      state.autoplayActive = true;
      if (state.clientState) {
        renderSpectatorControls(state.clientState);
      }
      autoplayTick();
    }
  }

  async function handleSelectTournamentTable(tableId) {
    if (state.sessionKind !== "tournament" || !state.tournamentId || !state.seatToken) return;
    if (state.busyRequest) return;
    state.busyRequest = true;
    try {
      const res = await apiRequest(
        `/api/tournaments/${encodeURIComponent(state.tournamentId)}/view_table`,
        { method: "POST", body: { table_id: tableId } }
      );
      if (res && res.state) applyClientState(res.state);
    } catch (err) {
      setStatusMessage(err.message || "Unable to switch table", true);
    } finally {
      state.busyRequest = false;
    }
  }

  async function cycleTournamentTable(delta) {
    const cs = state.clientState;
    if (!cs || cs.session_kind !== "tournament" || !state.tournamentId || !state.seatToken) {
      return;
    }
    if (state.busyRequest) return;
    const tables = getNavigableTournamentTables(cs);
    if (tables.length <= 1) return;
    const curIdx = tables.findIndex((t) => t.table_id === cs.viewed_table_id);
    const baseIdx = curIdx >= 0 ? curIdx : 0;
    const nextIdx = (baseIdx + delta + tables.length) % tables.length;
    const targetTableId = tables[nextIdx].table_id;
    if (targetTableId === cs.viewed_table_id) return;
    const prevTableId = cs.viewed_table_id;
    await handleSelectTournamentTable(targetTableId);
    await sendUiEvent({
      event_type: "table_cycle",
      details: {
        delta,
        from_table_id: prevTableId,
        to_table_id: targetTableId,
      },
    });
  }

  async function handleTournamentRebuy(accept) {
    if (!state.tournamentId || !state.seatToken || state.busyRequest) return;
    dom.tournRebuyError.classList.add("hidden");
    state.busyRequest = true;
    try {
      const res = await apiRequest(
        `/api/tournaments/${encodeURIComponent(state.tournamentId)}/rebuy`,
        { method: "POST", body: { accept: Boolean(accept) } }
      );
      if (res && res.state) applyClientState(res.state);
    } catch (err) {
      dom.tournRebuyError.textContent = err.message || "Re-buy request failed";
      dom.tournRebuyError.classList.remove("hidden");
    } finally {
      state.busyRequest = false;
    }
  }

  async function handleTournamentSimulateToFinish() {
    if (!state.tournamentId || !state.seatToken || state.busyRequest) return;
    dom.tournBustError.classList.add("hidden");
    state.busyRequest = true;
    try {
      const res = await apiRequest(
        `/api/tournaments/${encodeURIComponent(state.tournamentId)}/simulate_to_finish`,
        { method: "POST", body: {} }
      );
      dom.tournamentBustModal.classList.add("hidden");
      if (res && res.state) applyClientState(res.state);
    } catch (err) {
      const msg = err.message || "Failed to simulate tournament";
      dom.tournBustError.textContent = msg;
      dom.tournBustError.classList.remove("hidden");
      setStatusMessage(msg, true);
    } finally {
      state.busyRequest = false;
    }
  }

  async function handleDownloadTournamentHistory() {
    if (!state.tournamentId || !state.seatToken || state.busyRequest) return;
    dom.tournResultsError.classList.add("hidden");
    state.busyRequest = true;
    try {
      const resp = await fetch(
        `/api/tournaments/${encodeURIComponent(state.tournamentId)}/history?format=txt`,
        {
          method: "GET",
          headers: { "X-Seat-Token": state.seatToken },
        }
      );
      if (!resp.ok) {
        throw new Error(`Download failed (HTTP ${resp.status})`);
      }
      const text = await resp.text();
      const filename = `pokerguac_tournament_${state.tournamentId.slice(0, 8)}.txt`;
      const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
      const blobUrl = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = blobUrl;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      URL.revokeObjectURL(blobUrl);
    } catch (err) {
      dom.tournResultsError.textContent = err.message || "Failed to download tournament history";
      dom.tournResultsError.classList.remove("hidden");
    } finally {
      state.busyRequest = false;
    }
  }

  async function createNewTournament(config) {
    stopAutoplay();
    const isSpec = config.mode === "tournament_spectator";
    const payload = {
      mode: config.mode,
      num_players: config.num_players,
      max_seats: 9,
      starting_stack: 10_000,
      buy_in: 100,
      hands_per_level: config.hands_per_level,
      rebuy_max_level: config.rebuy_max_level,
      max_rebuys_per_player: config.max_rebuys_per_player,
      allow_bot_rebuys: config.allow_bot_rebuys,
      human_unlimited_rebuys: isSpec ? false : config.human_unlimited_rebuys,
      bot_lineup: config.bot_lineup,
      shot_clock_sec: isSpec ? null : config.shot_clock_sec,
      reveal_all_cards: isSpec ? Boolean(config.reveal_all_cards) : false,
    };

    const res = await apiRequest("/api/tournaments", {
      method: "POST",
      headers: {},
      body: payload,
    });
    state.sessionKind = "tournament";
    state.sessionId = null;
    state.tournamentId = res.tournament_id;
    state.seatToken = res.seat_token;
    state.uiPrefs.deckStyle = config.deck_style || "2color";
    state.uiPrefs.hotkeysEnabled = config.hotkeys_enabled !== false;
    state.uiPrefs.confirmAllinModal = Boolean(config.confirm_allin_modal);
    state.lastHumanMoveKey = null;
    state.dismissedMoveKey = null;
    state.bustModalShownForTid = null;
    state.tournResultsDismissedKey = null;
    state.winnerModalDismissedKey = null;
    state.lastBetRangeKey = null;
    state.lastHistoryCount = -1;
    dom.winnerModal.classList.add("hidden");
    dom.tournamentResultsModal.classList.add("hidden");
    if (state.uiPrefs.deckStyle === "4color") {
      await sendUiEvent({ event_type: "card_style", details: { card_style: "four_color" } });
      if (res.state && res.state.benchmark_settings) {
        res.state.benchmark_settings.card_style = "four_color";
      }
    }
    if (state.uiPrefs.hotkeysEnabled === false) {
      await sendUiEvent({ event_type: "hotkeys_enabled", details: { hotkeys_enabled: false } });
      if (res.state && res.state.benchmark_settings) {
        res.state.benchmark_settings.hotkeys_enabled = false;
      }
    }
    if (state.uiPrefs.confirmAllinModal === true) {
      await sendUiEvent({ event_type: "confirm_allin_modal", details: { confirm_allin_modal: true } });
      if (res.state && res.state.benchmark_settings) {
        res.state.benchmark_settings.confirm_allin_modal = true;
      }
    }
    applyClientState(res.state);
    connectWebSocket();
  }

  async function createNewSession(config) {
    stopAutoplay();
    const payload = {
      mode: config.mode,
      num_players: config.num_players,
      max_seats: 9,
      sb: 50,
      bb: 100,
      ante: 0,
      starting_stack: config.stack_bb * 100,
      carry_over_stacks: true,
      human_seat: config.mode === "spectator" ? null : 0,
      bot_types: config.bot_types,
      deck_style: config.deck_style,
      hotkeys_enabled: config.hotkeys_enabled,
      confirm_allin_modal: config.confirm_allin_modal,
      reveal_all_cards: config.mode === "spectator" ? config.reveal_all_cards : false,
    };
    if (config.shot_clock_sec !== undefined) {
      payload.shot_clock_sec = config.shot_clock_sec;
    }

    const res = await apiRequest("/api/sessions", {
      method: "POST",
      headers: {},
      body: payload,
    });
    state.sessionKind = "session";
    state.tournamentId = null;
    state.sessionId = res.session_id;
    state.seatToken = res.seat_token;
    state.winnerModalDismissedKey = null;
    state.lastBetRangeKey = null;
    state.lastHistoryCount = -1;
    dom.winnerModal.classList.add("hidden");
    dom.tournamentResultsModal.classList.add("hidden");
    applyClientState(res.state);
    connectWebSocket();
  }

  function openNewTableModal(preferredMode = null) {
    const cs = state.clientState;
    if (preferredMode) {
      dom.cfgMode.value = preferredMode;
    } else if (cs) {
      dom.cfgMode.value = cs.mode;
    }
    if (cs && cs.session_kind !== "tournament") {
      dom.cfgNumPlayers.value = String(cs.num_players);
      dom.cfgStackBb.value = String(Math.max(10, Math.round(cs.starting_stack / cs.bb)));
      dom.cfgShotClock.value = String(cs.shot_clock_sec || 0);
      dom.cfgDeckStyle.value = (cs.benchmark_settings && cs.benchmark_settings.deck_style) || "2color";
      dom.cfgHotkeys.checked = Boolean(cs.benchmark_settings && cs.benchmark_settings.hotkeys_enabled);
      dom.cfgConfirmAllin.checked = Boolean(cs.benchmark_settings && cs.benchmark_settings.confirm_allin_modal);
      dom.cfgRevealCards.checked = Boolean(cs.reveal_all_cards);
    } else if (cs && cs.session_kind === "tournament") {
      dom.cfgDeckStyle.value = state.uiPrefs.deckStyle || "2color";
      dom.cfgHotkeys.checked = Boolean(state.uiPrefs.hotkeysEnabled);
      dom.cfgConfirmAllin.checked = Boolean(state.uiPrefs.confirmAllinModal);
      dom.cfgRevealCards.checked = Boolean(cs.reveal_all_cards);
    }
    syncModalModeFields();
    dom.modalError.classList.add("hidden");
    dom.newTableModal.classList.remove("hidden");
  }

  function syncModalModeFields() {
    const mode = dom.cfgMode.value;
    const isTourn = mode === "tournament" || mode === "tournament_spectator";
    const isSpec = mode === "spectator" || mode === "tournament_spectator";

    dom.cfgCashSeatsField.classList.toggle("hidden", isTourn);
    dom.cfgCashStackField.classList.toggle("hidden", isTourn);
    dom.tournamentCfgSection.classList.toggle("hidden", !isTourn);

    const humanPlayingTourn = mode === "tournament";
    dom.cfgTournHumanUnlimited.disabled = !humanPlayingTourn;
    dom.cfgTournUnlimRow.style.opacity = humanPlayingTourn ? "1" : "0.45";
    if (!humanPlayingTourn) dom.cfgTournHumanUnlimited.checked = false;

    dom.cfgRevealCards.disabled = !isSpec;
    dom.cfgRevealRow.style.opacity = isSpec ? "1" : "0.45";
    if (!isSpec) dom.cfgRevealCards.checked = false;

    const isCustom = dom.cfgBotPreset.value === "custom";
    dom.cfgBotCustom.classList.toggle("hidden", !isCustom);
  }

  function resolveBotLineupFromModal(isTournament = false) {
    const preset = dom.cfgBotPreset.value;
    if (preset === "mixed") {
      return isTournament
        ? ["tag", "lag", "nit", "equity", "calling_station"]
        : ["tag", "lag", "nit", "calling_station", "random"];
    }
    if (preset === "custom") {
      const parts = dom.cfgBotCustom.value
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      return parts.length > 0 ? parts : ["tag", "lag", "nit"];
    }
    return [preset];
  }

  async function loadAvailableBots() {
    try {
      const res = await apiRequest("/api/bots");
      state.availableBots = Array.isArray(res.bots) ? res.bots : [];
      const ppoOpt = dom.cfgBotPreset.querySelector('option[value="universal_ppo"]');
      const ppoInfo = state.availableBots.find((b) => b.id === "universal_ppo");
      if (ppoOpt && ppoInfo && !ppoInfo.available) {
        ppoOpt.textContent = "Universal PPO (checkpoint missing)";
        ppoOpt.disabled = true;
      }
      const deepCfrOpt = dom.cfgBotPreset.querySelector('option[value="deep_cfr"]');
      const deepCfrInfo = state.availableBots.find((b) => b.id === "deep_cfr");
      if (deepCfrOpt && deepCfrInfo && !deepCfrInfo.available) {
        deepCfrOpt.textContent = "Deep CFR (Neural GTO — checkpoint missing)";
        deepCfrOpt.disabled = true;
      }
    } catch (_err) {
      state.availableBots = [];
    }
  }

  function defaultBotsForAutoCreate() {
    const ppo = state.availableBots.find((b) => b.id === "universal_ppo");
    if (ppo && ppo.available) {
      return ["universal_ppo", "tag", "lag", "nit", "calling_station"];
    }
    return ["tag", "lag", "nit", "calling_station", "random"];
  }

  function bindEvents() {
    // Discrete action buttons
    dom.btnFold.addEventListener("click", () => handleDiscreteClick(0));
    dom.btnCheckCall.addEventListener("click", () => handleDiscreteClick(1));
    dom.btnBet33.addEventListener("click", () => handleDiscreteClick(2));
    dom.btnBet75.addEventListener("click", () => handleDiscreteClick(3));
    dom.btnBetPot.addEventListener("click", () => handleDiscreteClick(4));
    dom.btnAllIn.addEventListener("click", () => handleDiscreteClick(5));
    dom.btnRaiseSubmit.addEventListener("click", handleRaiseSubmit);

    // Disabled wrapper click telemetry (grounding error tracking)
    document.querySelectorAll(".control-btn-wrap").forEach((wrap) => {
      wrap.addEventListener("click", () => {
        const btn = wrap.querySelector("button");
        if (btn && btn.disabled) {
          const controlId = wrap.dataset.control || btn.id;
          setStatusMessage(`Control disabled: ${controlId}`, true);
          sendUiEvent({
            event_type: "disabled_control_click",
            details: { control: controlId },
          });
        }
      });
    });

    // Bidirectional slider <-> numeric input
    dom.betSlider.addEventListener("input", () => {
      dom.betInput.value = dom.betSlider.value;
      updateRaiseButtonText();
    });

    dom.betInput.addEventListener("input", () => {
      const val = Number(dom.betInput.value);
      const min = Number(dom.betSlider.min);
      const max = Number(dom.betSlider.max);
      if (Number.isFinite(val) && val >= min && val <= max) {
        dom.betSlider.value = String(Math.round(val));
      }
      updateRaiseButtonText();
    });

    dom.betInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        handleRaiseSubmit();
      }
    });

    dom.btnNextHand.addEventListener("click", handleNextHand);
    dom.btnSpectatorNextHand.addEventListener("click", handleNextHand);

    // Spectator controls
    dom.btnStepTurn.addEventListener("click", handleSpectatorStep);
    dom.btnAutoplay.addEventListener("click", toggleAutoplay);
    dom.autoplaySpeed.addEventListener("input", () => {
      dom.autoplaySpeedLabel.textContent = `${dom.autoplaySpeed.value}ms`;
    });
    dom.toggleRevealCards.addEventListener("change", async () => {
      if (!state.seatToken) return;
      try {
        if (state.sessionKind === "tournament" && state.tournamentId) {
          const res = await apiRequest(
            `/api/tournaments/${encodeURIComponent(state.tournamentId)}/spectator_config`,
            {
              method: "POST",
              body: { reveal_all_cards: dom.toggleRevealCards.checked },
            }
          );
          if (res && res.state) applyClientState(res.state);
          return;
        }
        if (!state.sessionId) return;
        const res = await apiRequest(
          `/api/sessions/${encodeURIComponent(state.sessionId)}/spectator_config`,
          {
            method: "POST",
            body: { reveal_all_cards: dom.toggleRevealCards.checked },
          }
        );
        if (res && res.state) applyClientState(res.state);
      } catch (err) {
        setStatusMessage(err.message || "Failed to update reveal setting", true);
      }
    });

    // Top bar toggles
    dom.toggleUnits.addEventListener("click", () => {
      state.unitMode = state.unitMode === "chips" ? "bb" : "chips";
      renderAll();
    });

    dom.toggleDeckStyle.addEventListener("click", async () => {
      const cs = state.clientState;
      if (!cs) return;
      if (cs.session_kind === "tournament") {
        const nextStyle = state.uiPrefs.deckStyle === "2color" ? "4color" : "2color";
        state.uiPrefs.deckStyle = nextStyle;
        await sendUiEvent({
          event_type: "card_style",
          details: { card_style: nextStyle === "4color" ? "four_color" : "two_color" },
        });
        await refreshState();
        return;
      }
      const cur = (cs.benchmark_settings && cs.benchmark_settings.deck_style) || "2color";
      const next = cur === "2color" ? "4color" : "2color";
      await sendUiEvent({ event_type: "deck_style", deck_style: next });
      await refreshState();
    });

    dom.toggleHotkeys.addEventListener("click", async () => {
      const cs = state.clientState;
      if (!cs) return;
      if (cs.session_kind === "tournament") {
        const nextVal = !state.uiPrefs.hotkeysEnabled;
        state.uiPrefs.hotkeysEnabled = nextVal;
        await sendUiEvent({
          event_type: "hotkeys_enabled",
          details: { hotkeys_enabled: nextVal },
        });
        await refreshState();
        return;
      }
      const cur = Boolean(cs.benchmark_settings && cs.benchmark_settings.hotkeys_enabled);
      await sendUiEvent({ event_type: "hotkeys_enabled", hotkeys_enabled: !cur });
      await refreshState();
    });

    dom.toggleConfirmAllin.addEventListener("click", async () => {
      const cs = state.clientState;
      if (!cs) return;
      if (cs.session_kind === "tournament") {
        const nextVal = !state.uiPrefs.confirmAllinModal;
        state.uiPrefs.confirmAllinModal = nextVal;
        await sendUiEvent({
          event_type: "confirm_allin_modal",
          details: { confirm_allin_modal: nextVal },
        });
        await refreshState();
        return;
      }
      const cur = Boolean(cs.benchmark_settings && cs.benchmark_settings.confirm_allin_modal);
      await sendUiEvent({ event_type: "confirm_allin_modal", confirm_allin_modal: !cur });
      await refreshState();
    });

    // Tournament controls & modals
    if (dom.btnPrevTable) {
      dom.btnPrevTable.addEventListener("click", () => cycleTournamentTable(-1));
    }
    if (dom.btnNextTable) {
      dom.btnNextTable.addEventListener("click", () => cycleTournamentTable(1));
    }
    dom.btnReturnMyTable.addEventListener("click", () => {
      const hs = state.clientState && state.clientState.human_status;
      if (hs && hs.table_id !== null && hs.table_id !== undefined) {
        handleSelectTournamentTable(hs.table_id);
      }
    });
    dom.btnDismissTransfer.addEventListener("click", () => {
      state.dismissedMoveKey = state.lastHumanMoveKey;
      renderAll();
    });
    dom.btnToggleStandings.addEventListener("click", () => {
      state.standingsCollapsed = !state.standingsCollapsed;
      if (state.clientState && state.clientState.session_kind === "tournament") {
        renderTournamentStandings(state.clientState);
      }
    });
    dom.btnStripNextRound.addEventListener("click", handleNextHand);
    dom.btnStripSimFinish.addEventListener("click", handleTournamentSimulateToFinish);
    dom.btnTournRebuyAccept.addEventListener("click", () => handleTournamentRebuy(true));
    dom.btnTournRebuyDecline.addEventListener("click", () => handleTournamentRebuy(false));
    dom.btnCloseBustModal.addEventListener("click", () => dom.tournamentBustModal.classList.add("hidden"));
    dom.btnTournSpectateRest.addEventListener("click", () => dom.tournamentBustModal.classList.add("hidden"));
    dom.btnTournSimFinish.addEventListener("click", handleTournamentSimulateToFinish);
    dom.btnCloseTournResults.addEventListener("click", () => {
      if (state.tournamentId) state.tournResultsDismissedKey = state.tournamentId;
      dom.tournamentResultsModal.classList.add("hidden");
    });
    dom.btnTournDownloadHistory.addEventListener("click", handleDownloadTournamentHistory);
    dom.btnTournNew.addEventListener("click", () => {
      if (state.tournamentId) state.tournResultsDismissedKey = state.tournamentId;
      dom.tournamentResultsModal.classList.add("hidden");
      openNewTableModal("tournament");
    });

    // New Table modal
    dom.btnNewTable.addEventListener("click", () => openNewTableModal(null));
    dom.btnCloseModal.addEventListener("click", () => dom.newTableModal.classList.add("hidden"));
    dom.btnCancelModal.addEventListener("click", () => dom.newTableModal.classList.add("hidden"));
    dom.cfgMode.addEventListener("change", syncModalModeFields);
    dom.cfgBotPreset.addEventListener("change", syncModalModeFields);

    dom.newTableForm.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      dom.modalError.classList.add("hidden");
      const mode = dom.cfgMode.value;
      const scVal = parseInt(dom.cfgShotClock.value, 10);
      const shotClock = Number.isFinite(scVal) && scVal > 0 ? scVal : null;

      try {
        if (mode === "tournament" || mode === "tournament_spectator") {
          const numPlayers = Math.max(12, Math.min(72, parseInt(dom.cfgTournPlayers.value, 10) || 18));
          const hpl = Math.max(1, Math.min(500, parseInt(dom.cfgTournHpl.value, 10) || 10));
          const cutoffRaw = dom.cfgTournRebuyCutoff.value;
          const rebuyMaxLevel = cutoffRaw === "auto" ? null : parseInt(cutoffRaw, 10);
          const maxRebuys = Math.max(0, Math.min(20, parseInt(dom.cfgTournMaxRebuys.value, 10) || 0));
          const botLineup = resolveBotLineupFromModal(true);

          await createNewTournament({
            mode,
            num_players: numPlayers,
            hands_per_level: hpl,
            rebuy_max_level: rebuyMaxLevel,
            max_rebuys_per_player: maxRebuys,
            allow_bot_rebuys: dom.cfgTournBotRebuys.checked,
            human_unlimited_rebuys: dom.cfgTournHumanUnlimited.checked,
            bot_lineup: botLineup,
            shot_clock_sec: shotClock,
            deck_style: dom.cfgDeckStyle.value,
            hotkeys_enabled: dom.cfgHotkeys.checked,
            confirm_allin_modal: dom.cfgConfirmAllin.checked,
            reveal_all_cards: dom.cfgRevealCards.checked,
          });
          dom.newTableModal.classList.add("hidden");
          return;
        }

        const numPlayers = Math.max(2, Math.min(9, parseInt(dom.cfgNumPlayers.value, 10) || 6));
        const stackBb = Math.max(10, parseInt(dom.cfgStackBb.value, 10) || 100);
        const botTypes = resolveBotLineupFromModal(false);

        await createNewSession({
          mode,
          num_players: numPlayers,
          stack_bb: stackBb,
          shot_clock_sec: shotClock,
          bot_types: botTypes,
          deck_style: dom.cfgDeckStyle.value,
          hotkeys_enabled: dom.cfgHotkeys.checked,
          confirm_allin_modal: dom.cfgConfirmAllin.checked,
          reveal_all_cards: dom.cfgRevealCards.checked,
        });
        dom.newTableModal.classList.add("hidden");
      } catch (err) {
        dom.modalError.textContent = err.message || "Failed to create table";
        dom.modalError.classList.remove("hidden");
      }
    });

    // Confirm All-In modal
    dom.btnConfirmAllin.addEventListener("click", () => {
      const payload = state.pendingAllInPayload;
      state.pendingAllInPayload = null;
      dom.confirmAllinModal.classList.add("hidden");
      if (payload) {
        submitAction(payload);
      }
    });

    dom.btnCancelAllin.addEventListener("click", async () => {
      const cancelledPayload = state.pendingAllInPayload;
      state.pendingAllInPayload = null;
      dom.confirmAllinModal.classList.add("hidden");
      await sendUiEvent({
        event_type: "confirm_allin_cancelled",
        details: { payload: cancelledPayload },
      });
    });

    // Winner modal actions
    dom.btnCloseWinnerModal.addEventListener("click", dismissWinnerModal);
    dom.btnDownloadHistory.addEventListener("click", handleDownloadHandHistory);
    dom.btnRefreshGame.addEventListener("click", handleRefreshGame);

    // Keyboard hotkeys
    document.addEventListener("keydown", (ev) => {
      if (!dom.winnerModal.classList.contains("hidden")) {
        if (ev.key === "Escape") {
          ev.preventDefault();
          dismissWinnerModal();
        }
        return;
      }
      if (!dom.tournamentResultsModal.classList.contains("hidden")) {
        if (ev.key === "Escape") {
          ev.preventDefault();
          if (state.tournamentId) state.tournResultsDismissedKey = state.tournamentId;
          dom.tournamentResultsModal.classList.add("hidden");
        }
        return;
      }

      const cs = state.clientState;
      if (!cs) return;
      if (!dom.newTableModal.classList.contains("hidden")) return;
      if (!dom.confirmAllinModal.classList.contains("hidden")) return;
      if (!dom.tournamentRebuyModal.classList.contains("hidden")) return;
      if (!dom.tournamentBustModal.classList.contains("hidden")) return;

      const activeTag = document.activeElement ? document.activeElement.tagName : "";
      if (activeTag === "INPUT" || activeTag === "SELECT" || activeTag === "TEXTAREA") {
        return;
      }

      const key = ev.key.toLowerCase();
      if (cs.session_kind === "tournament") {
        const hotkeysEnabled = Boolean(
          (cs.benchmark_settings && typeof cs.benchmark_settings.hotkeys_enabled === "boolean")
            ? cs.benchmark_settings.hotkeys_enabled
            : state.uiPrefs.hotkeysEnabled
        );
        if (!hotkeysEnabled) return;

        if (key === "q") {
          ev.preventDefault();
          cycleTournamentTable(-1);
          return;
        }
        if (key === "r") {
          ev.preventDefault();
          cycleTournamentTable(1);
          return;
        }
        if (cs.status !== "in_round" || cs.mode === "tournament_spectator") return;
      } else {
        if (cs.game_over || cs.mode === "spectator") return;
        if (!cs.benchmark_settings || !cs.benchmark_settings.hotkeys_enabled) return;
      }

      if (key === "f") {
        ev.preventDefault();
        handleDiscreteClick(0);
      } else if (key === "c") {
        ev.preventDefault();
        handleDiscreteClick(1);
      } else if (key === "1") {
        ev.preventDefault();
        handleDiscreteClick(2);
      } else if (key === "2") {
        ev.preventDefault();
        handleDiscreteClick(3);
      } else if (key === "3") {
        ev.preventDefault();
        handleDiscreteClick(4);
      } else if (key === "a") {
        ev.preventDefault();
        handleDiscreteClick(5);
      } else if (key === "b") {
        if (!dom.betInput.disabled) {
          ev.preventDefault();
          dom.betInput.focus();
          dom.betInput.select();
        }
      }
    });
  }

  async function init() {
    cacheDom();
    bindEvents();
    await loadAvailableBots();

    const params = new URLSearchParams(window.location.search);
    const paramMode = params.get("mode");
    state.urlBenchmarkMode = paramMode === "benchmark";
    const existingSid = params.get("session_id");
    const existingTid = params.get("tournament_id");
    const existingToken = params.get("token");

    if (existingTid && existingToken) {
      state.sessionKind = "tournament";
      state.tournamentId = existingTid;
      state.seatToken = existingToken;
      await refreshState();
      connectWebSocket();
      return;
    }

    if (existingSid && existingToken) {
      state.sessionKind = "session";
      state.sessionId = existingSid;
      state.seatToken = existingToken;
      await refreshState();
      connectWebSocket();
      return;
    }

    const deckParam = params.get("deck_style");
    const deckStyle = deckParam === "4color" ? "4color" : "2color";

    const hotkeysParam = params.get("hotkeys");
    const hotkeysEnabled = hotkeysParam !== "0" && hotkeysParam !== "false";

    const confirmParam = params.get("confirm_allin");
    const confirmAllin = confirmParam === "1" || confirmParam === "true";

    const shotClockParam = params.get("shot_clock");
    let shotClockSec;
    if (shotClockParam !== null) {
      const parsedSc = parseInt(shotClockParam, 10);
      shotClockSec = Number.isFinite(parsedSc) && parsedSc > 0 ? parsedSc : null;
    }

    if (paramMode === "tournament" || paramMode === "tournament_spectator") {
      const npParam = parseInt(params.get("num_players") || "", 10);
      const numPlayers = Number.isFinite(npParam) && npParam >= 12 && npParam <= 72 ? npParam : 18;
      const hplParam = parseInt(params.get("hands_per_level") || "", 10);
      const hpl = Number.isFinite(hplParam) && hplParam >= 1 && hplParam <= 500 ? hplParam : 10;
      const revealParam = params.get("reveal");
      const revealCards = paramMode === "tournament_spectator" && (revealParam === "1" || revealParam === "true");
      const botsParam = params.get("bots");
      const botLineup = botsParam
        ? botsParam.split(",").map((s) => s.trim()).filter(Boolean)
        : ["tag", "lag", "nit", "equity", "calling_station"];

      try {
        await createNewTournament({
          mode: paramMode,
          num_players: numPlayers,
          hands_per_level: hpl,
          rebuy_max_level: null,
          max_rebuys_per_player: 2,
          allow_bot_rebuys: true,
          human_unlimited_rebuys: false,
          bot_lineup: botLineup,
          shot_clock_sec: shotClockSec ?? null,
          deck_style: deckStyle,
          hotkeys_enabled: hotkeysEnabled,
          confirm_allin_modal: confirmAllin,
          reveal_all_cards: revealCards,
        });
      } catch (err) {
        setStatusMessage(err.message || "Failed to initialize tournament", true);
      }
      return;
    }

    const mode =
      paramMode === "benchmark" || paramMode === "spectator" || paramMode === "play"
        ? paramMode
        : "play";

    const numPlayersParam = parseInt(params.get("num_players") || "", 10);
    const numPlayers =
      Number.isFinite(numPlayersParam) && numPlayersParam >= 2 && numPlayersParam <= 9
        ? numPlayersParam
        : 6;

    const stackBbParam = parseInt(params.get("stack_bb") || "", 10);
    const stackBb = Number.isFinite(stackBbParam) && stackBbParam >= 10 ? stackBbParam : 100;

    const revealParam = params.get("reveal");
    const revealCards = mode === "spectator" && (revealParam === "1" || revealParam === "true");

    const botsParam = params.get("bots");
    const botTypes = botsParam
      ? botsParam.split(",").map((s) => s.trim()).filter(Boolean)
      : defaultBotsForAutoCreate();

    try {
      await createNewSession({
        mode,
        num_players: numPlayers,
        stack_bb: stackBb,
        shot_clock_sec: shotClockSec,
        bot_types: botTypes,
        deck_style: deckStyle,
        hotkeys_enabled: hotkeysEnabled,
        confirm_allin_modal: confirmAllin,
        reveal_all_cards: revealCards,
      });
    } catch (err) {
      setStatusMessage(err.message || "Failed to initialize session", true);
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
