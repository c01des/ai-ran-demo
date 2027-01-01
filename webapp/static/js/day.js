// The day received so far: the last message of the server and the complete history.

export class Day {
  constructor(config) {
    this.config = config;
    this.now = null;        // last message
    this.intervals = [];    // one entry per 5 minutes, see KPIS in webapp/recorder.py
    this.modeChanges = [];  // tick, gnb, mode
    this.policies = [];     // one line per A1 policy
    this.events = [];       // tick, kind, gnb, text
    this.outages = [];      // failures and false alarms
    this.checks = [];       // the last 30 minutes of anomaly checks: tick, scores, streaks
    this.lastDecision = null;
    this.ticksPerInterval = config.seconds_per_decision / config.seconds_per_tick;
  }

  /** Add a message. Returns true if the day started again. */
  add(message) {
    const restarted = this.now !== null && this.now.run !== message.run;
    addEnd(this.intervals, message.intervals, message.interval_count);
    addEnd(this.modeChanges, message.mode_changes, message.mode_change_count);
    addEnd(this.policies, message.policies, message.policy_count);
    addEnd(this.events, message.events, message.event_count);
    if (message.outages) this.outages = message.outages; // null = nothing changed
    if (restarted) this.checks = [];
    const firstNew = message.checks[0]?.tick ?? Infinity;
    this.checks = [...this.checks.filter((check) => check.tick < firstNew), ...message.checks].slice(-180);
    if (message.decision) this.lastDecision = message.decision;
    else if (message.decision_count === 0) this.lastDecision = null;
    this.now = message;
    return restarted;
  }

  gnb(id) {
    return this.now.cells.find((cell) => cell.id === id);
  }

  /** Position of a gNB in the lists that have one value per gNB. */
  column(id) {
    return this.config.gnbs.findIndex((gnb) => gnb.id === id);
  }

  /** Periods of one gNB: [{ mode, from, to }], in ticks. */
  periods(id) {
    const changes = this.modeChanges.filter((change) => change.gnb === id);
    return changes.map((change, i) => ({
      mode: change.mode,
      from: change.tick,
      to: i + 1 < changes.length ? changes[i + 1].tick : this.now.tick,
    }));
  }

  modeAt(id, tick) {
    return this.modeChanges.findLast((change) => change.gnb === id && change.tick <= tick)?.mode;
  }

  modeName(mode) {
    return mode === "failed" ? "Failed" : this.config.modes.find((m) => m.id === mode).name;
  }
}

/**
 * A message contains the end of each list. After a lost connection it contains the
 * complete lists, so the old end is removed first.
 */
function addEnd(list, newEntries, count) {
  list.length = count - newEntries.length;
  list.push(...newEntries);
}
