import { Audio, Video } from "@remotion/media";
import { AbsoluteFill, Sequence, staticFile } from "remotion";
import { Captions } from "./Captions";
import { Explainer } from "./Explainer";
import { Hook } from "./Hook";

// Frame boundaries, set by where the voiceover says each thing (30 fps).
export const HOOK = 251;
export const RECORDING = 102;
export const EXPLAINER = 780;
export const TOTAL = HOOK + RECORDING + EXPLAINER;

const REC_W = 1080;
const REC_H = (830 / 632) * REC_W;

export const Full: React.FC = () => {
  return (
    <AbsoluteFill style={{ backgroundColor: "#181818" }}>
      <Sequence name="Hook" from={0} durationInFrames={HOOK}>
        <Hook />
      </Sequence>
      <Sequence name="Lichess recording" from={HOOK} durationInFrames={RECORDING}>
        <AbsoluteFill style={{ backgroundColor: "#181818" }}>
          <Video
            src={staticFile("rec.mp4")}
            style={{ position: "absolute", left: 0, top: (1920 - REC_H) / 2, width: REC_W, height: REC_H }}
          />
        </AbsoluteFill>
      </Sequence>
      <Sequence name="Explainer" from={HOOK + RECORDING} durationInFrames={EXPLAINER}>
        <Explainer />
      </Sequence>
      <Audio src={staticFile("voice.wav")} />
      <Captions />
    </AbsoluteFill>
  );
};
