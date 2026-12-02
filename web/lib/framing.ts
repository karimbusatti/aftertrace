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
export const FRAMING = { zoom: 1.45, fy: 0.44 } as const;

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
