import { AbsoluteFill, Easing, Img, interpolate, Sequence, staticFile, useCurrentFrame } from "remotion";
import { Mosaic } from "./camera";

const snap = Easing.bezier(0.16, 1, 0.3, 1);

const MosaicShot: React.FC = () => {
  const frame = useCurrentFrame();
  const t = interpolate(frame, [58, 76], [0, 1], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
    easing: snap,
  });
  // Full mosaic, then a snap into the left eye where the boards are readable.
  const cx = interpolate(t, [0, 1], [0.5, 0.325]);
  const cy = interpolate(t, [0, 1], [0.5, 0.245]);
  const zoom = interpolate(t, [0, 1], [1, 7]);
  return <Mosaic cx={cx} cy={cy} zoom={zoom} />;
};

export const Hook: React.FC = () => {
  return (
    <AbsoluteFill style={{ backgroundColor: "#000" }}>
      <Sequence name="Mosaic, snap zoom" from={0} durationInFrames={181}>
        <MosaicShot />
      </Sequence>
      <Sequence name="Original photo" from={181} durationInFrames={39}>
        <Img
          src={staticFile("meimei.jpg")}
          style={{ width: "100%", height: "100%", objectFit: "cover" }}
        />
      </Sequence>
      <Sequence name="Mosaic again" from={220} durationInFrames={31}>
        <Mosaic cx={0.5} cy={0.5} zoom={1} />
      </Sequence>
    </AbsoluteFill>
  );
};
