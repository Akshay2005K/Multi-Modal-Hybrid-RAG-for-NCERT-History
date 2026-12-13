import type { NextConfig } from "next";

const api = (process.env.NCERT_API_ORIGIN ?? "http://127.0.0.1:8000").replace(/\/$/, "");

const config: NextConfig = {
  devIndicators: false,
  experimental: { proxyTimeout: 180_000 },
  async rewrites() {
    return [{ source: "/api/:path*", destination: api + "/api/:path*" }];
  },
};

export default config;
