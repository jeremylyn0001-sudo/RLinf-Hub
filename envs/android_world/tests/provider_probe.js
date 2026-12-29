// Diagnostic only. Attach to a provider process in a disposable emulator.
// Report completed requests without URIs, values, or SQL text.
Java.perform(function () {
  const binder = Java.use("android.os.Binder");
  const transport = Java.use("android.content.ContentProvider$Transport");
  const db = Java.use("android.database.sqlite.SQLiteConnection");
  const pending = new Map();

  db.executeForChangedRowCount.implementation = function (...args) {
    const count = this.executeForChangedRowCount(...args);
    const rows = pending.get(Process.getCurrentThreadId());
    if (rows) rows.push(count);
    return count;
  };

  for (const phase of ["update", "applyBatch"]) {
    transport[phase].implementation = function (...args) {
      const caller = binder.getCallingPid(), tid = Process.getCurrentThreadId();
      const previous = pending.get(tid), rows = [];
      pending.set(tid, rows);
      try {
        const result = this[phase](...args);
        // Batch length includes reads and is not a changed-row count.
        const info = phase === "update" ? {count: result} : {operations: result.length};
        send({phase, caller, tid, rows, ...info});
        return result;
      } finally {
        if (previous) pending.set(tid, previous);
        else pending.delete(tid);
      }
    };
  }
  send({phase: "ready"});
});
