import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "MindMate",
  description: "A calm, private space to pause, reflect, and work through things.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
