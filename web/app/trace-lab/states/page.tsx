"use client";

import { useEffect, useState } from "react";
import {
  Observed, Afterimage, EmptyCamera, Temporal, Face, HumanMachine, Destroy,
} from "./compositions";

/**
 * The seven signature states, in isolation.
 *
 * A dev harness, not a product surface: each state is reachable on its own so
 * it can be photographed and held against Claude Design without the sequence
 * around it. The switcher is chrome and never ships — production reaches these
 * compositions through the opening's own state machine, not through a rail.
 *
 * The stage is a fixed 390x844 because the design is authored at exactly that
 * size and every rect in it is a design pixel. Matching first, adapting second.
 */

const STATES = [
  { id: "observed", n: "02", name: "OBSERVED", el: <Observed /> },
  { id: "afterimage", n: "04", name: "AFTERIMAGE", el: <Afterimage /> },
  { id: "empty", n: "06", name: "EMPTY CAMERA", el: <EmptyCamera /> },
  { id: "temporal", n: "08", name: "TEMPORAL", el: <Temporal /> },
  { id: "face", n: "09", name: "FACE", el: <Face /> },
  { id: "compare", n: "11", name: "HUMAN / MACHINE", el: <HumanMachine /> },
  { id: "destroy", n: "15", name: "DESTROY", el: <Destroy /> },
] as const;

type StateId = (typeof STATES)[number]["id"];

export default function StatesHarness() {
  const [id, setId] = useState<StateId>("observed");
  const [chrome, setChrome] = useState(true);

  useEffect(() => {
    const p = new URLSearchParams(window.location.search);
    const s = p.get("state") as StateId | null;
    if (s && STATES.some((x) => x.id === s)) setId(s);
    setChrome(p.get("bare") !== "1");
  }, []);

  const active = STATES.find((s) => s.id === id) ?? STATES[0];

  return (
    <main style={{ minHeight: "100dvh", background: "#000", display: "flex", justifyContent: "center" }}>
      <div
        style={{
          position: "relative",
          width: 390,
          height: 844,
          background: "#000",
          overflow: "hidden",
          paddingTop: "env(safe-area-inset-top)",
          paddingBottom: "env(safe-area-inset-bottom)",
        }}
      >
        {/* Remount on state change so each composition builds its own fields. */}
        <div key={active.id} style={{ position: "absolute", inset: 0 }}>
          {active.el}
        </div>
      </div>

      {chrome && (
        <nav
          style={{
            position: "fixed", left: 8, bottom: 8, zIndex: 50,
            display: "flex", gap: 8, flexWrap: "wrap",
            font: "400 9px/1 var(--font-mono), monospace", letterSpacing: "0.2em",
          }}
        >
          {STATES.map((s) => (
            <button
              key={s.id}
              onClick={() => setId(s.id)}
              style={{
                background: "none", border: "none", padding: 0, cursor: "pointer",
                color: s.id === id ? "#f0f0ec" : "#54544e",
              }}
            >
              {s.n}
            </button>
          ))}
        </nav>
      )}
    </main>
  );
}
