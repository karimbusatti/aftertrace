"use client";

import { createContext, useCallback, useContext, useMemo, useState } from "react";
import { publicEffects, effectById, transitionBetween } from "./index";
import type { EffectDefinition, TransitionKind } from "./types";

/**
 * One selection state for the whole product.
 *
 * There is exactly one "current effect" at any moment and every screen reads
 * it from here — the explore rail, the alter control, the render call and the
 * result label are all looking at the same value rather than passing an id
 * down through props and drifting apart.
 *
 * The alter value is held per effect, so moving along the rail and coming back
 * returns to the setting you left rather than resetting to the default.
 */

interface SelectionValue {
  /** The rail, in order. Never assume its length. */
  effects: EffectDefinition[];
  index: number;
  effect: EffectDefinition;
  /** How the last move happened, for the screen that draws it. */
  lastTransition: TransitionKind;
  alter: number;
  setAlter(v: number): void;
  go(delta: number): void;
  select(id: string): void;
}

const Ctx = createContext<SelectionValue | null>(null);

export function SelectionProvider({
  children,
  initialId,
}: {
  children: React.ReactNode;
  initialId?: string;
}) {
  const effects = useMemo(() => publicEffects(), []);
  const startAt = Math.max(0, initialId ? effects.findIndex((e) => e.id === initialId) : 0);

  const [index, setIndex] = useState(startAt);
  const [lastTransition, setLastTransition] = useState<TransitionKind>("cut");
  const [alterById, setAlterById] = useState<Record<string, number>>({});

  const effect = effects[index] ?? effects[0];

  const move = useCallback(
    (next: number) => {
      setIndex((prev) => {
        const from = effects[prev] ?? null;
        const to = effects[next];
        if (!to) return prev;
        setLastTransition(transitionBetween(from, to));
        return next;
      });
    },
    [effects]
  );

  const go = useCallback(
    (delta: number) => {
      if (effects.length === 0) return;
      setIndex((prev) => {
        const next = (prev + delta + effects.length) % effects.length;
        const from = effects[prev] ?? null;
        setLastTransition(transitionBetween(from, effects[next]));
        return next;
      });
    },
    [effects]
  );

  const select = useCallback(
    (id: string) => {
      const next = effects.findIndex((e) => e.id === id);
      if (next >= 0) move(next);
    },
    [effects, move]
  );

  const alter = alterById[effect.id] ?? effect.alter?.value ?? 0;
  const setAlter = useCallback(
    (v: number) => setAlterById((prev) => ({ ...prev, [effect.id]: v })),
    [effect.id]
  );

  const value = useMemo<SelectionValue>(
    () => ({ effects, index, effect, lastTransition, alter, setAlter, go, select }),
    [effects, index, effect, lastTransition, alter, setAlter, go, select]
  );

  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useSelection(): SelectionValue {
  const v = useContext(Ctx);
  if (!v) throw new Error("useSelection must be used inside <SelectionProvider>");
  return v;
}

/** Read-only lookup for screens that are handed an id rather than a selection. */
export function useEffect_(id: string): EffectDefinition | undefined {
  return effectById(id);
}
