"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { BrandMark, Icon } from "../lib/icons";

const links = [
  ["/", "home", "Home"],
  ["/chat", "message-circle", "Chat"],
  ["/video", "video", "Video Chat"],
  ["/journal", "book-open", "Journal"],
  ["/insights", "chart-column", "Insights"],
  ["/twin", "brain", "My Twin"],
  ["/settings", "settings", "Settings"],
] as const;

export function Shell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  return (
    <div className={`app-shell ${pathname === "/chat" ? "chat-app-shell" : ""}`}>
      <header className="shell-topbar">
        <Link href="/" className="brand" aria-label="MindMate home">
          <BrandMark className="brand-logo" />
          <span className="brand-copy"><strong>MindMate</strong><small>A kinder mind, every day</small></span>
        </Link>
      </header>
      <div className={`shell-workspace ${pathname === "/chat" ? "chat-workspace-shell" : ""}`}>
        <aside className="sidebar">
          <nav className="nav-list" aria-label="Main navigation">
            {links.map(([href, icon, label]) => <Link key={href} href={href} className={`nav-link ${pathname === href ? "active" : ""}`} aria-current={pathname === href ? "page" : undefined}>
              <Icon name={icon} size={25} className="nav-icon" /><span>{label}</span>
            </Link>)}
          </nav>
          <div className="side-card">
            <span className="side-card-leaf"><Icon name="leaf" size={35} strokeWidth={1.6} /></span>
            <strong>You’re doing great</strong>
            <span>Small steps create big change.</span>
          </div>
        </aside>
        <main className={`main ${pathname === "/chat" ? "chat-main" : ""}`}><div className="page">{children}</div></main>
      </div>
      <nav className="mobile-nav" aria-label="Mobile navigation">
        {links.map(([href, icon, label]) => <Link key={href} href={href} className={pathname === href ? "active" : ""} aria-current={pathname === href ? "page" : undefined}>
          <Icon name={icon} size={20} /><span>{label}</span>
        </Link>)}
      </nav>
    </div>
  );
}

export function Notice({ kind = "info", children }: { kind?: "info" | "success" | "error" | "warning"; children: React.ReactNode }) {
  return <div className={`notice notice-${kind}`} role={kind === "error" ? "alert" : "status"}>{children}</div>;
}

export function PageHeader({ eyebrow, title, description, badge, badgeIcon = "lock" }: { eyebrow: string; title: string; description: string; badge?: React.ReactNode; badgeIcon?: "lock" | "leaf" }) {
  return <header className="route-header">
    <div><span className="mobile-brand">MindMate</span><p className="route-eyebrow">{eyebrow}</p><h1>{title}</h1><p className="route-description">{description}</p></div>
    {badge && <span className="route-badge"><Icon name={badgeIcon} size={16} />{badge}</span>}
  </header>;
}
