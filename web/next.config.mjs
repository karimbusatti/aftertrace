/** @type {import('next').NextConfig} */
const nextConfig = {
  // A production build for device testing can run beside `next dev` without
  // the two overwriting each other's output. Unset, this is the default.
  distDir: process.env.NEXT_DIST_DIR || ".next",
  // The street, the people and the person finder are large and rarely change.
  async headers() {
    const value = "public, max-age=86400, stale-while-revalidate=604800";
    return ["/street/:path*", "/people/:path*", "/mp/:path*"].map((source) => ({ source, headers: [{ key: "Cache-Control", value }] }));
  },
};

export default nextConfig;
