"use client";

import Link from "next/link";
import Image from "next/image";
import { Shell } from "./shell";
import { Icon } from "../lib/icons";

const choices = [
  { href: "/journal", icon: "book-open" as const, title: "A moment to reflect", copy: "Make room for your thoughts, one page at a time.", action: "Open Journal", tone: "mint" },
  { href: "/insights", icon: "chart-column" as const, title: "Notice the little things", copy: "Explore the patterns in what you choose to share.", action: "Explore Insights", tone: "blue" },
  { href: "/twin", icon: "brain" as const, title: "Get to know your patterns", copy: "Visit My Twin and review your journey at your own pace.", action: "Visit My Twin", tone: "lilac" },
];

export default function Home() {
  return <Shell>
    <div className="home-shell">
      <header className="home-header">
        <div>
          <span className="mobile-brand">MindMate</span>
          <p className="home-eyebrow">A LITTLE SPACE FOR YOU</p>
          <h1>Come as you are.</h1>
          <p>It’s good to have you here. Let’s take today one small step at a time.</p>
        </div>
        <span className="gentle-tag"><Icon name="leaf" size={18} /> Your pace. Your choice.</span>
      </header>

      <section className="home-hero" aria-labelledby="home-hero-title">
        <div className="home-hero-copy">
          <span className="home-eyebrow">PAUSE. BREATHE. BEGIN AGAIN.</span>
          <h2 id="home-hero-title">A lighter mind<br />starts with a little space.</h2>
          <p>You don’t need the perfect words or a plan. Talk things through, reflect quietly, or simply take a breath.</p>
          <div className="home-actions">
            <Link href="/chat" className="home-primary"><Icon name="message-circle" size={20} />Let’s talk <span aria-hidden="true">→</span></Link>
            <Link href="/video" className="home-secondary"><Icon name="video" size={20} />Start a video check-in</Link>
          </div>
          <span className="home-no-pressure">No rush. Start wherever feels comfortable.</span>
        </div>
        <Image className="home-garden" src="/home-garden.svg" alt="A peaceful illustrated corner with plants, a sunny window and a cup of tea" width={800} height={500} sizes="(max-width: 700px) 100vw, 45vw" priority />
      </section>

      <section className="home-explore" aria-labelledby="home-explore-title">
        <div className="section-heading"><h2 id="home-explore-title">What feels right today?</h2><p>There’s more than one way to check in with yourself.</p></div>
        <div className="home-choices">
          {choices.map((choice) => <Link key={choice.href} href={choice.href} className={`home-choice ${choice.tone}`}>
            <span className="choice-icon"><Icon name={choice.icon} size={25} /></span>
            <h3>{choice.title}</h3><p>{choice.copy}</p>
            <span className="home-card-link">{choice.action}<span aria-hidden="true">↗</span></span>
          </Link>)}
        </div>
      </section>

      <section className="home-pause" aria-label="A gentle breathing pause">
        <span className="pause-icon"><Icon name="wind" size={27} /></span>
        <div><h2>A little pause can be enough.</h2><details><summary>Try a gentle breathing pause</summary><p>Let your shoulders soften. Breathe in comfortably, then let your breath out slowly. Repeat a few times, without forcing it. If focusing on breathing feels uncomfortable, notice your feet on the floor instead.</p></details></div>
        <span className="pause-note">Nothing to achieve.<br />Just a moment for you.</span>
      </section>

      <footer className="home-footer"><Icon name="lock" size={15} /><span>You choose what to share and save. <Link href="/settings">Manage your privacy</Link>.</span><span>Support, not a substitute for professional care.</span></footer>
    </div>
  </Shell>;
}
