import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "History with Context",
  description: "Find and verify answers across the Class 11 and Class 12 NCERT history books.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
