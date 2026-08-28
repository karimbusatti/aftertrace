import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        // Black and white only. No accent token exists on purpose — if a
        // component needs colour it must come from media or a real system
        // state, not from the palette.
        ink: "var(--ink)",
        surface: "var(--surface)",
        "surface-high": "var(--surface-high)",
        white: "var(--white)",
        "grey-1": "var(--grey-1)",
        "grey-2": "var(--grey-2)",
        "grey-3": "var(--grey-3)",
        alert: "var(--alert)",
      },
      borderColor: {
        DEFAULT: "var(--line)",
        line: "var(--line)",
        "line-soft": "var(--line-soft)",
        "line-faint": "var(--line-faint)",
      },
      fontFamily: {
        // Set by next/font in layout.tsx.
        sans: ["var(--font-grotesk)", "system-ui", "sans-serif"],
        // The human voice. Single token so the face can be swapped without
        // touching a single composition.
        human: ["var(--font-human)", "Georgia", "serif"],
        mono: ["var(--font-mono)", "ui-monospace", "monospace"],
      },
      letterSpacing: {
        tightest: "-0.045em",
      },
      borderRadius: {
        // Square geometry. Radius only where it is functional.
        none: "0",
        DEFAULT: "0",
        sm: "2px",
      },
      transitionTimingFunction: {
        mech: "cubic-bezier(0.22, 0.61, 0.36, 1)",
      },
    },
  },
  plugins: [],
};
export default config;
