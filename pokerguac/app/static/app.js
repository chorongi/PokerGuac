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
    sessionId: null,
    seatToken: null,
    clientState: null,
    availableBots: [],
    unitMode: "chips", // "chips" | "bb"
    ws: null,
    wsReconnectTimer: null,
    autoplayActive: false,
    autoplayTimer: null,
    shotClockTimer: null,
    shotClockAnchorPerfMs: 0,
    shotClockRemainingSnapshotMs: null,
    pendingAllInPayload: null,
    winnerModalDismissedKey: null,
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
    if (!state.sessionId || !state.seatToken) return null;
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
    if (!state.sessionId || !state.seatToken) return;

    const proto = window.location.protocol === "https:" ? "wss://" : "ws://";
    const url =
      proto +
      window.location.host +
      `/ws/sessions/${encodeURIComponent(state.sessionId)}?token=${encodeURIComponent(state.seatToken)}`;

    const ws = new WebSocket(url);
    state.ws = ws;

    ws.onopen = function () {
      updateWsStatus(true);
    };

    ws.onmessage = function (event) {
      try {
        const msg = JSON.parse(event.data);
        if (msg && msg.session_id === state.sessionId && typeof msg.state_version === "number") {
          applyClientState(msg);
        }
      } catch (_err) {
        // ignore malformed frames
      }
    };

    ws.onclose = function () {
      updateWsStatus(false);
      if (state.sessionId && state.seatToken) {
        state.wsReconnectTimer = setTimeout(connectWebSocket, 1200);
      }
    };

    ws.onerror = function () {
      updateWsStatus(false);
    };
  }

  function applyClientState(nextState) {
    if (!nextState) return;
    if (
      state.clientState &&
      state.clientState.session_id === nextState.session_id &&
      typeof nextState.state_version === "number" &&
      nextState.state_version < state.clientState.state_version
    ) {
      return;
    }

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
            return `${w.player_id} wins ${formatAmount(seatWonAmount(w), cs.bb)}${cat}`;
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
      nameRow.textContent = seat.is_human ? `Hero (S${seat.seat_idx})` : seat.player_id;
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
      dom.btnRaiseSubmit.textContent = `Raise To ${formatAmount(Number(rawVal), cs.bb)}`;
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
      if (!cs || !cs.shot_clock_sec || state.shotClockRemainingSnapshotMs === null) return;
      const elapsed = performance.now() - state.shotClockAnchorPerfMs;
      const remMs = Math.max(0, state.shotClockRemainingSnapshotMs - elapsed);
      const totalMs = cs.shot_clock_sec * 1000;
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
    const actor = entry.is_human ? `Hero (S${entry.seat})` : entry.player_id;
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

  function renderAll() {
    const cs = state.clientState;
    if (!cs) return;
    renderTopBar(cs);
    renderBoardAndPot(cs);
    renderSeats(cs);
    renderActionControls(cs);
    renderSpectatorHud(cs);
    renderHistory(cs);
    renderWinnerModal(cs);
  }

  async function refreshState() {
    if (!state.sessionId || !state.seatToken) return;
    try {
      const next = await apiRequest(
        `/api/sessions/${encodeURIComponent(state.sessionId)}/state`
      );
      applyClientState(next);
    } catch (_err) {
      // ignore transient poll error
    }
  }

  async function submitAction(payload) {
    if (!state.sessionId || !state.seatToken || state.busyRequest) return;
    state.busyRequest = true;
    try {
      const res = await apiRequest(
        `/api/sessions/${encodeURIComponent(state.sessionId)}/action`,
        {
          method: "POST",
          body: payload,
        }
      );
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
    const confirmEnabled = Boolean(
      cs && cs.benchmark_settings && cs.benchmark_settings.confirm_allin_modal
    );
    if (confirmEnabled) {
      state.pendingAllInPayload = payload;
      dom.confirmAllinMessage.textContent = confirmLabel;
      dom.confirmAllinModal.classList.remove("hidden");
      return;
    }
    submitAction(payload);
  }

  function handleDiscreteClick(actionIdx) {
    const cs = state.clientState;
    if (!cs || !cs.hand_in_progress || !cs.legal_actions) return;
    if (!cs.legal_actions.action_mask[actionIdx]) return;

    if (actionIdx === 5) {
      const target = cs.legal_actions.bucket_targets["5"] || cs.legal_actions.max_raise_to;
      maybeConfirmAndSubmit(
        { discrete_action: 5 },
        `Commit All-In to ${formatAmount(target, cs.bb)}?`
      );
      return;
    }
    submitAction({ discrete_action: actionIdx });
  }

  async function handleRaiseSubmit() {
    const cs = state.clientState;
    if (!cs || !cs.hand_in_progress || !cs.legal_actions) return;
    const legal = cs.legal_actions;
    if (!legal.can_raise_open) return;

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
        `Commit All-In to ${formatAmount(parsed, cs.bb)}?`
      );
      return;
    }
    submitAction({ kind: "raise_to", raise_to: parsed });
  }

  async function handleNextHand() {
    if (!state.sessionId || !state.seatToken || state.busyRequest) return;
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
    if (!state.sessionId || !state.seatToken || state.busyRequest) return;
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
    if (state.clientState.game_over) {
      stopAutoplay();
      return;
    }
    if (state.clientState.hand_in_progress) {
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
    if (state.clientState && state.clientState.game_over) {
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
    state.sessionId = res.session_id;
    state.seatToken = res.seat_token;
    state.winnerModalDismissedKey = null;
    state.lastBetRangeKey = null;
    state.lastHistoryCount = -1;
    dom.winnerModal.classList.add("hidden");
    applyClientState(res.state);
    connectWebSocket();
  }

  function openNewTableModal() {
    const cs = state.clientState;
    if (cs) {
      dom.cfgMode.value = cs.mode;
      dom.cfgNumPlayers.value = String(cs.num_players);
      dom.cfgStackBb.value = String(Math.max(10, Math.round(cs.starting_stack / cs.bb)));
      dom.cfgShotClock.value = String(cs.shot_clock_sec || 0);
      dom.cfgDeckStyle.value = (cs.benchmark_settings && cs.benchmark_settings.deck_style) || "2color";
      dom.cfgHotkeys.checked = Boolean(cs.benchmark_settings && cs.benchmark_settings.hotkeys_enabled);
      dom.cfgConfirmAllin.checked = Boolean(cs.benchmark_settings && cs.benchmark_settings.confirm_allin_modal);
      dom.cfgRevealCards.checked = Boolean(cs.reveal_all_cards);
    }
    syncModalModeFields();
    dom.modalError.classList.add("hidden");
    dom.newTableModal.classList.remove("hidden");
  }

  function syncModalModeFields() {
    const isSpec = dom.cfgMode.value === "spectator";
    dom.cfgRevealCards.disabled = !isSpec;
    dom.cfgRevealRow.style.opacity = isSpec ? "1" : "0.45";
    if (!isSpec) dom.cfgRevealCards.checked = false;

    const isCustom = dom.cfgBotPreset.value === "custom";
    dom.cfgBotCustom.classList.toggle("hidden", !isCustom);
  }

  function resolveBotLineupFromModal() {
    const preset = dom.cfgBotPreset.value;
    if (preset === "mixed") {
      return ["tag", "lag", "nit", "calling_station", "random"];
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
      if (!state.sessionId || !state.seatToken) return;
      try {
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
      const cur = (cs.benchmark_settings && cs.benchmark_settings.deck_style) || "2color";
      const next = cur === "2color" ? "4color" : "2color";
      await sendUiEvent({ event_type: "deck_style", deck_style: next });
      await refreshState();
    });

    dom.toggleHotkeys.addEventListener("click", async () => {
      const cs = state.clientState;
      if (!cs) return;
      const cur = Boolean(cs.benchmark_settings && cs.benchmark_settings.hotkeys_enabled);
      await sendUiEvent({ event_type: "hotkeys_enabled", hotkeys_enabled: !cur });
      await refreshState();
    });

    dom.toggleConfirmAllin.addEventListener("click", async () => {
      const cs = state.clientState;
      if (!cs) return;
      const cur = Boolean(cs.benchmark_settings && cs.benchmark_settings.confirm_allin_modal);
      await sendUiEvent({ event_type: "confirm_allin_modal", confirm_allin_modal: !cur });
      await refreshState();
    });

    // New Table modal
    dom.btnNewTable.addEventListener("click", openNewTableModal);
    dom.btnCloseModal.addEventListener("click", () => dom.newTableModal.classList.add("hidden"));
    dom.btnCancelModal.addEventListener("click", () => dom.newTableModal.classList.add("hidden"));
    dom.cfgMode.addEventListener("change", syncModalModeFields);
    dom.cfgBotPreset.addEventListener("change", syncModalModeFields);

    dom.newTableForm.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      dom.modalError.classList.add("hidden");
      const mode = dom.cfgMode.value;
      const numPlayers = Math.max(2, Math.min(9, parseInt(dom.cfgNumPlayers.value, 10) || 6));
      const stackBb = Math.max(10, parseInt(dom.cfgStackBb.value, 10) || 100);
      const scVal = parseInt(dom.cfgShotClock.value, 10);
      const shotClock = Number.isFinite(scVal) && scVal > 0 ? scVal : null;
      const botTypes = resolveBotLineupFromModal();

      try {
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

      const cs = state.clientState;
      if (!cs || cs.game_over || cs.mode === "spectator") return;
      if (!cs.benchmark_settings || !cs.benchmark_settings.hotkeys_enabled) return;
      if (!dom.newTableModal.classList.contains("hidden")) return;
      if (!dom.confirmAllinModal.classList.contains("hidden")) return;

      const activeTag = document.activeElement ? document.activeElement.tagName : "";
      if (activeTag === "INPUT" || activeTag === "SELECT" || activeTag === "TEXTAREA") {
        return;
      }

      const key = ev.key.toLowerCase();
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
      } else if (key === "r") {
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
    const mode =
      paramMode === "benchmark" || paramMode === "spectator" || paramMode === "play"
        ? paramMode
        : "play";

    const existingSid = params.get("session_id");
    const existingToken = params.get("token");

    if (existingSid && existingToken) {
      state.sessionId = existingSid;
      state.seatToken = existingToken;
      await refreshState();
      connectWebSocket();
      return;
    }

    const numPlayersParam = parseInt(params.get("num_players") || "", 10);
    const numPlayers =
      Number.isFinite(numPlayersParam) && numPlayersParam >= 2 && numPlayersParam <= 9
        ? numPlayersParam
        : 6;

    const stackBbParam = parseInt(params.get("stack_bb") || "", 10);
    const stackBb = Number.isFinite(stackBbParam) && stackBbParam >= 10 ? stackBbParam : 100;

    const deckParam = params.get("deck_style");
    const deckStyle = deckParam === "4color" ? "4color" : "2color";

    const hotkeysParam = params.get("hotkeys");
    const hotkeysEnabled = hotkeysParam !== "0" && hotkeysParam !== "false";

    const confirmParam = params.get("confirm_allin");
    const confirmAllin = confirmParam === "1" || confirmParam === "true";

    const revealParam = params.get("reveal");
    const revealCards = mode === "spectator" && (revealParam === "1" || revealParam === "true");

    const botsParam = params.get("bots");
    const botTypes = botsParam
      ? botsParam.split(",").map((s) => s.trim()).filter(Boolean)
      : defaultBotsForAutoCreate();

    const shotClockParam = params.get("shot_clock");
    let shotClockSec;
    if (shotClockParam !== null) {
      const parsedSc = parseInt(shotClockParam, 10);
      shotClockSec = Number.isFinite(parsedSc) && parsedSc > 0 ? parsedSc : null;
    }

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
