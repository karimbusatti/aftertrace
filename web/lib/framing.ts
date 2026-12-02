/**
 * ONE FRAMING FOR EVERY ENGINE.
 *
 * The browser is a tall box and the clips are not. Everything shown in it —
 * the raw footage, a character field, a server render — is cut to the box's
 * aspect and then zoomed about a point a little above centre, because at 1:1 a
 * pedestrian is a few cells across and every field collapses into texture.
 *
 * This lives in a leaf module because three unrelated places need the same
 * numbers and none of them should import each other: the trace-field engines
 * crop in `placeFrame`, the browser crops raw media in CSS, and the server is
 * told the same rectangle so a Python render does not come back framed
 * differently from the preview it was chosen from.
 */
export const FRAMING: { zoom: number; fy: number } = { zoom: 1.45, fy: 0.44 };

/**
 * The demo street needs the crop: at 1:1 a pedestrian is a few cells across.
 * A visitor's own footage does not — they filmed what they meant to film, and
 * zooming into a selfie cuts their face off. So the framing follows the
 * source. Everything reads FRAMING at the moment it sets up, so this must be
 * called BEFORE the fields that should use it are mounted.
 */
export function setFraming(kind: "demo" | "own"): void {
  if (kind === "demo") { FRAMING.zoom = 1.45; FRAMING.fy = 0.44; }
  else { FRAMING.zoom = 1.0; FRAMING.fy = 0.5; }
}

/** The CSS that reproduces it for plain HTML media of any aspect. */
export function framingStyle(): {
  objectFit: "cover";
  objectPosition: string;
  transform: string;
} {
  return {
    objectFit: "cover",
    objectPosition: `50% ${Math.round(FRAMING.fy * 100)}%`,
    transform: `scale(${FRAMING.zoom})`,
  };
}
