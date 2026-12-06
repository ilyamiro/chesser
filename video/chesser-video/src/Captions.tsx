import { useCurrentFrame, useVideoConfig } from "remotion";
import { WORDS } from "./words";

const GOLD = "#FFD54A";

type Page = { start: number; end: number; words: typeof WORDS };

const PAGES: Page[] = (() => {
  const byPage = new Map<number, typeof WORDS>();
  for (const w of WORDS) byPage.set(w.page, [...(byPage.get(w.page) ?? []), w]);
  const ordered = [...byPage.values()];
  return ordered.map((words, i) => {
    const next = ordered[i + 1]?.[0].start ?? Infinity;
    // A page stays up until the next one starts, but not through a long silence.
    return { start: words[0].start - 0.04, end: Math.min(next, words[words.length - 1].start + 1.2), words };
  });
})();

/** Small bottom subtitles; the word being spoken is highlighted. */
export const Captions: React.FC = () => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const t = frame / fps;
  const page = PAGES.find((p) => t >= p.start && t < p.end);
  if (!page) return null;
  const active = page.words.filter((w) => w.start <= t).length - 1;

  return (
    <div
      style={{
        position: "absolute",
        left: 90,
        right: 90,
        bottom: 330,
        textAlign: "center",
        fontFamily: "system-ui, 'Helvetica Neue', Arial, sans-serif",
        fontSize: 46,
        fontWeight: 700,
        lineHeight: 1.25,
        color: "#fff",
        textShadow: "0 0 6px #000, 0 2px 4px #000, 0 0 2px #000",
      }}
    >
      {page.words.map((w, i) => (
        <span key={i} style={{ color: i === active ? GOLD : "#fff" }}>
          {w.text}{" "}
        </span>
      ))}
    </div>
  );
};
