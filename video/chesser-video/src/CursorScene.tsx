import { AbsoluteFill, Easing, interpolate, useCurrentFrame } from "remotion";
import { COLS, H, Mosaic, ROWS, toScreen } from "./camera";

// The board to open: on the cat's paw.
export const PAW_COL = 7;
export const PAW_ROW = 16;

const CLICK = 200;
const LAG = 9;
const px = (frame: number) =>
  interpolate(
    frame,
    [0, 45, 90, 135, 170, 192],
    [0.66, 0.46, 0.55, 0.41, 0.47, (PAW_COL + 0.5) / COLS],
    {
      extrapolateLeft: "clamp",
      extrapolateRight: "clamp",
      easing: Easing.inOut(Easing.quad),
    },
  );
const py = (frame: number) =>
  interpolate(
    frame,
    [0, 45, 90, 135, 170, 192],
    [0.3, 0.43, 0.55, 0.68, 0.755, (PAW_ROW + 0.5) / ROWS],
    {
      extrapolateLeft: "clamp",
      extrapolateRight: "clamp",
      easing: Easing.inOut(Easing.quad),
    },
  );

const Cursor: React.FC<{ x: number; y: number; scale: number }> = ({ x, y, scale }) => (
  <svg
    width={64}
    height={64}
    viewBox="0 0 24 24"
    style={{
      position: "absolute",
      left: x - 5,
      top: y - 3,
      scale: String(scale),
      transformOrigin: "5px 3px",
      filter: "drop-shadow(0 3px 4px rgba(0,0,0,.5))",
    }}
  >
    <path
      d="M5 3 L5 19 L9.2 15.2 L12 21 L14.6 19.8 L11.9 14.2 L17.5 14 Z"
      fill="#fff"
      stroke="#000"
      strokeWidth={1.2}
      strokeLinejoin="round"
    />
  </svg>
);

export const CursorScene: React.FC = () => {
  const frame = useCurrentFrame();
  const zoom = interpolate(frame, [0, 120, 200], [1.6, 2.6, 4.2], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: Easing.inOut(Easing.quad),
  });
  // The camera trails the cursor a little, so the cursor leads and the frame follows.
  const cx = px(frame - LAG);
  const cy = py(frame - LAG);
  const cur = toScreen(px(frame), py(frame), cx, cy, zoom);

  const col = Math.min(COLS - 1, Math.floor(px(frame) * COLS));
  const row = Math.min(ROWS - 1, Math.floor(py(frame) * ROWS));
  const cell = toScreen(col / COLS, row / ROWS, cx, cy, zoom);
  const boardW = cell.w / COLS;
  const boardH = H * zoom / ROWS;

  const press = interpolate(frame, [CLICK, CLICK + 3, CLICK + 8], [1, 0.82, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });
  const flash = interpolate(frame, [CLICK, CLICK + 4, CLICK + 14], [0, 0.5, 0.18], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  return (
    <AbsoluteFill style={{ backgroundColor: "#000" }}>
      <Mosaic cx={cx} cy={cy} zoom={zoom} />
      <div
        style={{
          position: "absolute",
          left: cell.x,
          top: cell.y,
          width: boardW,
          height: boardH,
          boxSizing: "border-box",
          border: "4px solid rgba(255,255,255,.9)",
          background: `rgba(255,255,255,${0.14 + flash})`,
        }}
      />
      <Cursor x={cur.x} y={cur.y} scale={press} />
    </AbsoluteFill>
  );
};
