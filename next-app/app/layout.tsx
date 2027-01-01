import type { Metadata } from "next";
import "./globals.css";
import AuthGateAndAutopilot from "./components/AuthGateAndAutopilot";

const SITE_URL = "https://verified-rag.onrender.com";
const OG_IMAGE_URL = `${SITE_URL}/og.png`;
const TITLE = "Verified RAG | Evidence-Grounded Claim Verification";
const DESCRIPTION =
  "Retrieval-augmented generation that retrieves knowledge, reranks passages with a cross-encoder, generates cited answers, and verifies each claim with natural language inference.";

export const metadata: Metadata = {
  metadataBase: new URL(SITE_URL),
  title: TITLE,
  description: DESCRIPTION,
  keywords: ["RAG", "Verified RAG", "NLI", "Hallucination Detection", "pgvector", "Cross-Encoder", "Supabase"],
  alternates: {
    canonical: "/",
  },
  openGraph: {
    title: TITLE,
    description: DESCRIPTION,
    type: "website",
    url: `${SITE_URL}/`,
    siteName: "Verified RAG",
    images: [
      {
        url: OG_IMAGE_URL,
        width: 1200,
        height: 627,
        alt: "Verified RAG — evidence-grounded retrieval and claim-level verification",
        type: "image/png",
      },
    ],
  },
  twitter: {
    card: "summary_large_image",
    title: TITLE,
    description: DESCRIPTION,
    images: [OG_IMAGE_URL],
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="bg-mesh min-h-screen text-slate-100 antialiased selection:bg-indigo-500 selection:text-white">
        <AuthGateAndAutopilot />
        {children}
      </body>
    </html>
  );
}
