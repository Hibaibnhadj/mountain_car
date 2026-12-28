import 'zone.js';
import { AfterViewInit, Component, ElementRef, OnDestroy, ViewChild } from '@angular/core';
import { CommonModule } from '@angular/common';
import { bootstrapApplication } from '@angular/platform-browser';

interface Frame { position: number; velocity: number; action: number; q_values: number[] }
interface Episode { steps: Frame[]; total_steps: number; terminated: boolean; final_position: number; final_velocity: number }
interface Agent { name: string; seed: number; cfg: Record<string, string | number> }
const API = 'http://localhost:8000';

@Component({
  selector: 'app-root', standalone: true, imports: [CommonModule],
  template: `
    <header><div class="header-inner"><div class="mark">∿</div><div><strong>Mountain Car</strong><span class="divider"> / </span><span>RL Playground</span></div><div class="tag">INTERACTIVE DEMO</div></div></header>
    <main>
      <section class="intro"><div class="eyebrow">REINFORCEMENT LEARNING · CONTROL LAB</div>
        <h1>Mountain Car simulator</h1><p>Watch a trained agent build momentum and navigate the valley.</p></section>
      <div *ngIf="offline" class="warning" role="alert">API unavailable. Start the FastAPI server on localhost:8000, then <button class="link" (click)="loadAgent()">retry connection</button>.</div>
      <section class="panel scene">
        <div class="panel-head"><div><div class="eyebrow">ENVIRONMENT</div><h2>Live trajectory</h2></div><div class="status"><i [class.active]="playing"></i>{{ status }}</div></div>
        <canvas #track aria-label="Mountain Car hill and vehicle"></canvas>
        <div class="progress"><div [style.width.%]="progress"></div></div>
        <div class="scene-foot"><span>MountainCar-v0</span><span>Step {{ frame ? index + 1 : 0 }} / {{ episode?.total_steps || '—' }}</span></div>
      </section>
      <div class="lower">
        <section class="panel controls"><div class="eyebrow">SESSION</div><h2>Controls</h2>
          <label for="seed">Episode seed <small>optional</small></label>
          <input id="seed" type="number" min="0" placeholder="Random seed" [value]="seed" (input)="seed = $any($event.target).value">
          <label for="speed">Playback speed <small>{{ speed }}×</small></label>
          <input id="speed" type="range" min="0.5" max="4" step="0.5" [value]="speed" (input)="speed = +$any($event.target).value">
          <div class="buttons"><button class="primary" (click)="start()" [disabled]="loading || offline">{{ loading ? 'Loading…' : 'Start' }}</button>
          <button (click)="pause()" [disabled]="!episode || finished">{{ playing ? 'Pause' : 'Resume' }}</button>
          <button (click)="replay()" [disabled]="!episode">Replay</button></div>
          <p class="error" *ngIf="error" role="alert">{{ error }}</p>
        </section>
        <section class="panel telemetry"><div class="eyebrow">AGENT STATE</div><h2>Telemetry</h2>
          <div class="metrics"><div><small>Position</small><strong>{{ frame ? frame.position.toFixed(4) : '—' }}</strong></div>
          <div><small>Velocity</small><strong>{{ frame ? frame.velocity.toFixed(4) : '—' }}</strong></div>
          <div><small>Action</small><strong>{{ frame ? actions[frame.action] : '—' }}</strong></div></div>
          <div class="qrow" *ngFor="let a of actions; let i = index" [class.chosen]="frame?.action === i"><span>{{ a }}</span><b>{{ frame ? frame.q_values[i].toFixed(3) : '—' }}</b></div>
        </section>
      </div>
      <section *ngIf="finished && episode" class="result" role="status"><strong>{{ episode.terminated ? 'Flag reached' : 'Flag not reached' }}</strong> · {{ episode.total_steps }} steps</section>
      <footer *ngIf="agent">Loaded agent · {{ agent.name }} · training seed {{ agent.seed }}</footer>
    </main>`
})
class App implements AfterViewInit, OnDestroy {
  @ViewChild('track') track!: ElementRef<HTMLCanvasElement>;
  agent?: Agent; episode?: Episode; index = 0; playing = false; loading = false;
  offline = false; finished = false; seed = ''; speed = 1; error = '';
  actions = ['Push left', 'No push', 'Push right'];
  private raf = 0; private last = 0; private carry = 0; private observer?: ResizeObserver;
  get frame() { return this.episode?.steps[this.index]; }
  get progress() { return this.episode ? (this.finished ? 100 : this.index / this.episode.total_steps * 100) : 0; }
  get status() { return this.playing ? 'Playing' : this.finished ? 'Complete' : this.episode ? 'Paused' : 'Ready'; }
  ngAfterViewInit() {
    this.observer = new ResizeObserver(() => this.draw());
    this.observer.observe(this.track.nativeElement); this.draw(); void this.loadAgent();
  }
  ngOnDestroy() { cancelAnimationFrame(this.raf); this.observer?.disconnect(); }
  async loadAgent() {
    try { const r = await fetch(API + '/agent'); if (!r.ok) throw Error(); this.agent = await r.json(); this.offline = false; }
    catch { this.offline = true; }
  }
  async start() {
    this.error = '';
    const seed = this.seed === '' ? undefined : Number(this.seed);
    if (seed !== undefined && (!Number.isSafeInteger(seed) || seed < 0)) { this.error = 'Enter a nonnegative integer seed.'; return; }
    this.playing = false; cancelAnimationFrame(this.raf); this.loading = true;
    try {
      const r = await fetch(API + '/simulate', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({seed}) });
      if (!r.ok) throw Error('Simulation request failed (' + r.status + ').');
      this.episode = await r.json(); this.replay();
    } catch (e) { this.error = e instanceof TypeError ? 'Cannot reach the API. Check the server and retry.' : String(e); }
    finally { this.loading = false; }
  }
  pause() {
    if (this.playing) { this.playing = false; cancelAnimationFrame(this.raf); }
    else if (this.episode && !this.finished && !this.loading) this.play();
  }
  replay() { if (!this.episode) return; cancelAnimationFrame(this.raf); this.index = 0; this.finished = false; this.carry = 0; this.draw(); this.play(); }
  private play() { this.playing = true; this.last = 0; this.raf = requestAnimationFrame(this.tick); }
  private tick = (now: number) => {
    if (!this.playing || !this.episode) return;
    if (this.last) this.carry += Math.min(now - this.last, 100) * this.speed / 30;
    this.last = now;
    const n = Math.floor(this.carry); this.carry -= n;
    this.index = Math.min(this.index + n, this.episode.steps.length - 1);
    if (this.index === this.episode.steps.length - 1) { this.finished = true; this.playing = false; }
    this.draw();
    if (this.playing) this.raf = requestAnimationFrame(this.tick);
  };
  private draw() {
    if (!this.track) return;
    const c = this.track.nativeElement, ctx = c.getContext('2d'); if (!ctx) return;
    const w = c.clientWidth, h = c.clientHeight, d = window.devicePixelRatio || 1;
    if (!w || !h) return;
    c.width = w * d; c.height = h * d; ctx.scale(d, d);
    const X = (x: number) => 24 + (x + 1.2) / 1.8 * (w - 48);
    const Y = (x: number) => h * .49 - Math.sin(3 * x) * h * .30;
    ctx.fillStyle = '#edf5ff'; ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = '#dce9f8'; ctx.lineWidth = 1;
    for (let x = 24; x < w; x += 32) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
    for (let y = 16; y < h; y += 32) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }
    ctx.beginPath(); ctx.moveTo(X(-1.2), h);
    for (let i = 0; i <= 180; i++) { const x = -1.2 + i / 100; ctx.lineTo(X(x), Y(x)); }
    ctx.lineTo(X(.6), h); ctx.closePath(); ctx.fillStyle = '#c6dcf5'; ctx.fill();
    ctx.beginPath();
    for (let i = 0; i <= 180; i++) { const x = -1.2 + i / 100; i ? ctx.lineTo(X(x), Y(x)) : ctx.moveTo(X(x), Y(x)); }
    ctx.strokeStyle = '#3978bc'; ctx.lineWidth = 3; ctx.stroke();
    const fx = X(.5), fy = Y(.5);
    ctx.strokeStyle = '#164d87'; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(fx, fy); ctx.lineTo(fx, fy - 42); ctx.stroke();
    ctx.fillStyle = '#1874cf'; ctx.beginPath(); ctx.moveTo(fx, fy - 42); ctx.lineTo(fx + 19, fy - 36); ctx.lineTo(fx, fy - 29); ctx.fill();
    const x = this.finished && this.episode ? this.episode.final_position : (this.frame?.position ?? -.5);
    ctx.save(); ctx.translate(X(x), Y(x) - 9); ctx.rotate(-Math.atan(3 * Math.cos(3*x) * h * .30 / ((w-48)/1.8)));
    ctx.fillStyle = '#1357a0'; ctx.beginPath(); ctx.roundRect(-17, -13, 34, 14, 5); ctx.fill();
    ctx.fillStyle = '#438cdb'; ctx.beginPath(); ctx.roundRect(-8, -20, 16, 9, 4); ctx.fill();
    ctx.fillStyle = '#123458'; for (const wx of [-10, 10]) { ctx.beginPath(); ctx.arc(wx, 2, 4, 0, Math.PI*2); ctx.fill(); }
    ctx.restore();
  }
}
bootstrapApplication(App).catch(console.error);
