import type { Metadata } from "next";
import { Barlow_Semi_Condensed, JetBrains_Mono, Public_Sans } from "next/font/google";
import "./globals.css";
import { Providers } from "@/components/Providers";

const barlow = Barlow_Semi_Condensed({
  variable: "--font-barlow-semi",
  subsets: ["latin"],
  weight: ["500", "600", "700"],
});

const publicSans = Public_Sans({
  variable: "--font-public-sans",
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
});

const jetbrainsMono = JetBrains_Mono({
  variable: "--font-jetbrains-mono",
  subsets: ["latin"],
  weight: ["400", "500"],
});

export const metadata: Metadata = {
  title: "DroneGuard — Security Investigation Desk",
  description: "Drone security video analyst powered by local Florence-2 and deterministic rules.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      data-theme="dark"
      className={`${barlow.variable} ${publicSans.variable} ${jetbrainsMono.variable} h-full antialiased`}
    >
      <body className="min-h-full bg-ink text-text flex flex-col">
        <Providers>{children}</Providers>
      </body>
    </html>
  );
}
