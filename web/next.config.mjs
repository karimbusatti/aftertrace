/** @type {import('next').NextConfig} */
const nextConfig = {
  // A production build for device testing can run beside `next dev` without
  // the two overwriting each other's output. Unset, this is the default.
  distDir: process.env.NEXT_DIST_DIR || ".next",
};

export default nextConfig;
