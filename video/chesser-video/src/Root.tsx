import { Composition } from "remotion";
import { CursorScene } from "./CursorScene";
import { Explainer } from "./Explainer";
import { Full, TOTAL } from "./Full";
import { Hook } from "./Hook";

const FPS = 30;

export const RemotionRoot: React.FC = () => {
  return (
    <>
      <Composition
        id="Hook"
        component={Hook}
        durationInFrames={251}
        fps={FPS}
        width={1080}
        height={1920}
      />
      <Composition
        id="Cursor"
        component={CursorScene}
        durationInFrames={230}
        fps={FPS}
        width={1080}
        height={1920}
      />
      <Composition
        id="Explainer"
        component={Explainer}
        durationInFrames={780}
        fps={FPS}
        width={1080}
        height={1920}
      />
      <Composition
        id="Full"
        component={Full}
        durationInFrames={TOTAL}
        fps={FPS}
        width={1080}
        height={1920}
      />
    </>
  );
};
