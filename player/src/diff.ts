export type DiffLine = { kind: " " | "+" | "-"; text: string };

/** Line diff by longest common subsequence; kernels are small so O(n*m) is fine. */
export function lineDiff(a: string, b: string): DiffLine[] {
  const A = a.split("\n"), B = b.split("\n");
  const n = A.length, m = B.length;
  const L = Array.from({ length: n + 1 }, () => new Int32Array(m + 1));
  for (let i = n - 1; i >= 0; i--)
    for (let j = m - 1; j >= 0; j--)
      L[i][j] = A[i] === B[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  const out: DiffLine[] = [];
  let i = 0, j = 0;
  while (i < n && j < m) {
    if (A[i] === B[j]) { out.push({ kind: " ", text: A[i] }); i++; j++; }
    else if (L[i + 1][j] >= L[i][j + 1]) out.push({ kind: "-", text: A[i++] });
    else out.push({ kind: "+", text: B[j++] });
  }
  while (i < n) out.push({ kind: "-", text: A[i++] });
  while (j < m) out.push({ kind: "+", text: B[j++] });
  return out;
}
