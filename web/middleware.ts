import { NextResponse } from "next/server";

/**
 * The benches are for working on, not for visiting. On the live site they, and
 * the unprocessed footage they use, do not exist.
 */
export function middleware() {
  return process.env.VERCEL_ENV === "production" ? new NextResponse("not found", { status: 404 }) : NextResponse.next();
}

export const config = { matcher: ["/trace-lab/:path*", "/lab/:path*", "/previews/:path*"] };
