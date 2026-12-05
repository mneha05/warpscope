import { useStore } from "../store";

/** Integer replay position; re-renders the caller when it changes. */
export function usePos() {
  return useStore((s) => Math.floor(s.pos));
}
