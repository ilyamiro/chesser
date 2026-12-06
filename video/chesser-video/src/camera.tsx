import { Img, staticFile } from "remotion";

export const W = 1080;
export const H = 1920;

// The mosaic is 16 x 21 boards; its aspect is what the camera needs.
export const COLS = 16;
export const ROWS = 21;
export const ASPECT = COLS / ROWS;

/** The full mosaic, with the camera centred on (cx, cy) as fractions of the image. */
export const Mosaic: React.FC<{ cx: number; cy: number; zoom: number }> = ({
  cx,
  cy,
  zoom,
}) => {
  const w = H * ASPECT * zoom;
  const h = H * zoom;
  return (
    <Img
      src={staticFile("meimei-hi.png")}
      style={{
        position: "absolute",
        width: w,
        height: h,
        left: W / 2 - cx * w,
        top: H / 2 - cy * h,
      }}
    />
  );
};

/** Screen position of an image-fraction point under the same camera. */
export const toScreen = (
  px: number,
  py: number,
  cx: number,
  cy: number,
  zoom: number,
) => {
  const w = H * ASPECT * zoom;
  const h = H * zoom;
  return { x: W / 2 + (px - cx) * w, y: H / 2 + (py - cy) * h, w, h };
};
