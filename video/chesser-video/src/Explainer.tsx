import { AbsoluteFill, Easing, Img, interpolate, staticFile, useCurrentFrame } from "remotion";
import { CANDIDATE_FENS, CELL, LUM, TARGET_FEN } from "./explainerData";

const BG = "#181818";
const ACCENT = "#58C4DD";
const GOLD = "#FFD54A";

// The photo, laid out as 16 x 21 square cells, like chesser crops it.
const COLS = 16;
const ROWS = 21;
const CELL_PX = 47.5;
const PX = 160;
const PY = 420;
const PW = COLS * CELL_PX;
const PH = ROWS * CELL_PX;

// The cell is lifted to the middle of the screen as one big board.
const BIG = 640;
const BX = (1080 - BIG) / 2;
const BY = 560;

const ease = Easing.bezier(0.4, 0, 0.2, 1);
const prog = (frame: number, a: number, b: number) =>
  interpolate(frame, [a, b], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: ease,
  });

const PIECE: Record<string, string> = {
  K: "wK", Q: "wQ", R: "wR", B: "wB", N: "wN", P: "wP",
  k: "bK", q: "bQ", r: "bR", b: "bB", n: "bN", p: "bP",
};

const parseFen = (fen: string) => {
  const rows: (string | null)[][] = [];
  for (const rank of fen.split(" ")[0].split("/")) {
    const row: (string | null)[] = [];
    for (const ch of rank) {
      if (/\d/.test(ch)) for (let i = 0; i < +ch; i++) row.push(null);
      else row.push(ch);
    }
    rows.push(row);
  }
  return rows;
};

const shade = (r: number, c: number) => {
  // Light and dark squares alternate a little around the measured brightness.
  const g = Math.max(0, Math.min(255, LUM[r][c] + ((r + c) % 2 ? -14 : 14)));
  return `rgb(${g},${g},${g})`;
};

/** A board whose squares carry the cell's brightness, optionally with pieces. */
const Board: React.FC<{ size: number; fen?: string; shadeOpacity: number }> = ({
  size,
  fen,
  shadeOpacity,
}) => {
  const sq = size / 8;
  const pieces = fen ? parseFen(fen) : null;
  return (
    <div style={{ position: "absolute", inset: 0, opacity: shadeOpacity }}>
      {LUM.map((row, r) =>
        row.map((_, c) => (
          <div
            key={`${r}-${c}`}
            style={{
              position: "absolute",
              left: c * sq,
              top: r * sq,
              width: sq,
              height: sq,
              background: shade(r, c),
            }}
          />
        )),
      )}
      {pieces?.map((row, r) =>
        row.map((p, c) =>
          p ? (
            <Img
              key={`p${r}-${c}`}
              src={staticFile(`pieces/${PIECE[p]}.svg`)}
              style={{ position: "absolute", left: c * sq, top: r * sq, width: sq, height: sq }}
            />
          ) : null,
        ),
      )}
    </div>
  );
};

const Lines: React.FC<{ frame: number }> = ({ frame }) => (
  <svg width={PW} height={PH} style={{ position: "absolute", left: PX, top: PY, overflow: "visible" }}>
    {Array.from({ length: COLS + 1 }, (_, i) => {
      const p = prog(frame, 22 + i * 1.5, 52 + i * 1.5);
      return (
        <line key={`v${i}`} x1={i * CELL_PX} y1={0} x2={i * CELL_PX} y2={PH * p} stroke="#fff" strokeWidth={1.5} opacity={0.85} />
      );
    })}
    {Array.from({ length: ROWS + 1 }, (_, i) => {
      const p = prog(frame, 50 + i * 1.2, 80 + i * 1.2);
      return (
        <line key={`h${i}`} x1={0} y1={i * CELL_PX} x2={PW * p} y2={i * CELL_PX} stroke="#fff" strokeWidth={1.5} opacity={0.85} />
      );
    })}
  </svg>
);

const Counter: React.FC<{ frame: number }> = ({ frame }) => {
  const n = Math.round(1391037391 * prog(frame, 362, 478));
  const visible = interpolate(frame, [356, 364, 486, 498], [0, 1, 1, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  return (
    <div
      style={{
        position: "absolute",
        top: 400,
        width: "100%",
        textAlign: "center",
        opacity: visible,
        fontFamily: "ui-monospace, Menlo, monospace",
        color: ACCENT,
      }}
    >
      <div style={{ fontSize: 30, color: "#aaa" }}>positions checked</div>
      <div style={{ fontSize: 64, fontWeight: 700 }}>{n.toLocaleString("en-US")}</div>
    </div>
  );
};

export const Explainer: React.FC = () => {
  const frame = useCurrentFrame();

  // Photo and grid dim while the cell is lifted out, then come back.
  const photoOpacity = interpolate(frame, [0, 14, 135, 207, 556, 610], [0, 1, 1, 0.16, 0.16, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  // Lift (135-175) and return (485-525) of the cell.
  const lift = prog(frame, 135, 207) * (1 - prog(frame, 556, 610));
  const cellX = PX + CELL.col * CELL_PX;
  const cellY = PY + CELL.row * CELL_PX;
  const x = interpolate(lift, [0, 1], [cellX, BX]);
  const y = interpolate(lift, [0, 1], [cellY, BY]);
  const s = interpolate(lift, [0, 1], [CELL_PX, BIG]);

  const showCell = frame >= 120;
  const highlight = interpolate(frame, [118, 126, 134, 140], [0, 1, 1, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  const cropGrid = prog(frame, 222, 255); // 8 x 8 sampling lines on the lifted crop
  const shadeIn = prog(frame, 262, 335);
  const searching = frame >= 360 && frame < 480;
  const fen = frame >= 480 ? TARGET_FEN : searching ? CANDIDATE_FENS[Math.floor((frame - 360) / 2) % CANDIDATE_FENS.length] : undefined;
  const settle = interpolate(frame, [480, 488, 540, 552], [0, 1, 1, 0], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  const rows = Math.floor(prog(frame, 606, 690) * ROWS + 0.0001);

  return (
    <AbsoluteFill style={{ backgroundColor: BG }}>
      <div style={{ position: "absolute", inset: 0, opacity: photoOpacity }}>
        <div style={{ position: "absolute", left: PX, top: PY, width: PW, height: PH, overflow: "hidden" }}>
          <Img src={staticFile("meimei.jpg")} style={{ width: "100%", height: "100%", objectFit: "cover" }} />
        </div>
        <Lines frame={frame} />
        <div
          style={{
            position: "absolute",
            left: cellX,
            top: cellY,
            width: CELL_PX,
            height: CELL_PX,
            boxSizing: "border-box",
            border: `3px solid ${GOLD}`,
            opacity: highlight,
          }}
        />
      </div>

      <div
        style={{
          position: "absolute",
          left: PX,
          top: PY,
          width: PW,
          height: PH,
          clipPath: `inset(0 0 ${(1 - rows / ROWS) * 100}% 0)`,
        }}
      >
        <Img src={staticFile("meimei-hi.png")} style={{ width: "100%", height: "100%" }} />
      </div>

      {showCell && (
        <div
          style={{
            position: "absolute",
            left: x,
            top: y,
            width: s,
            height: s,
            overflow: "hidden",
            outline: lift > 0.02 ? `3px solid ${settle > 0 ? GOLD : "#fff"}` : "none",
          }}
        >
          {frame < 610 && (
            <div style={{ position: "absolute", inset: 0 }}>
              <Img
                src={staticFile("meimei.jpg")}
                style={{
                  position: "absolute",
                  width: s * COLS,
                  height: s * ROWS,
                  left: -CELL.col * s,
                  top: -CELL.row * s,
                  objectFit: "cover",
                }}
              />
            </div>
          )}
          <Board size={s} fen={fen} shadeOpacity={frame >= 262 ? shadeIn : 0} />
          <svg width={s} height={s} style={{ position: "absolute", inset: 0, opacity: cropGrid * (1 - prog(frame, 335, 360)) }}>
            {Array.from({ length: 9 }, (_, i) => (
              <g key={i}>
                <line x1={(i * s) / 8} y1={0} x2={(i * s) / 8} y2={s} stroke="#fff" strokeWidth={1.5} />
                <line x1={0} y1={(i * s) / 8} x2={s} y2={(i * s) / 8} stroke="#fff" strokeWidth={1.5} />
              </g>
            ))}
          </svg>
        </div>
      )}

      <Counter frame={frame} />
    </AbsoluteFill>
  );
};
