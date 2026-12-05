"""Causal per-window RecallPose inference, as timed on the edge device (Section "Deployment").

Each call to :meth:`OnlineRecallPose.step` uses only the CSI received so far:
  adc        A-DC logits of newly completed 33-frame windows; action evidence = mean of the last ``history``;
             Top-K segment weights posterior^2 / segments-per-action
  source     frozen source model on the window: anchors, root estimates R0 of its frames
  retrieval  57 band levels (``LAG`` frames ahead), running z-score, CSI embedding, cosine to every
             segment offset, one forward step of the offset path (advance +-TOL free, else -BETA)
  teacher    weighted segment poses, root displacements and features at the chosen offsets;
             root base = trailing mean of R0 over the last 33 frames
  adapted    RecallPose forward on the window with that teacher (sharing the source-model state)
The offline evaluation z-scores band levels over the whole recording and smooths the root teacher with a centred
filter; the online path replaces both with causal versions.
"""

import time

import torch

from .retrieval.bank import BETA, LAG, POWER, TOL, WINDOW


class OnlineRecallPose:
    def __init__(self, model, classifier, enc_c, memory, topk=5, history=5, device='cuda'):
        """memory: source_memory.npz arrays (actions, embeddings, relative, root, features) as tensors."""
        self.model, self.classifier, self.enc_c = model, classifier, enc_c
        self.topk, self.history, self.device = topk, history, torch.device(device)
        m = {k: torch.as_tensor(v, device=self.device) for k, v in memory.items()}
        self.actions, self.emb = m['actions'].long(), m['embeddings'].float()
        self.pose = m['relative'].float().flatten(2)          # [M, 99, 51]
        self.root, self.feat = m['root'].float(), m['features'].float()
        self.counts = torch.bincount(self.actions, minlength=27).float()

    def _sync(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def reset(self, length):
        """Start a new recording of ``length`` frames."""
        T, dev = length, self.device
        self.T = T
        self.raw = torch.zeros((T, 342), device=dev)          # packet-mean raw CSI received so far
        self.got = 0
        self.band = torch.zeros((T, 57), device=dev)
        self.s1 = torch.zeros(57, device=dev, dtype=torch.float64)
        self.s2 = torch.zeros_like(self.s1)
        self.cnt = 0
        self.logits, self.next_adc = [], 0
        self.r0 = torch.zeros((T, 3), device=dev)
        self.score, self.prev = None, None

    def receive(self, first, raw_frames):
        """raw_frames [n,3,114,10] unnormalized CSI of frames first..first+n-1."""
        n = len(raw_frames)
        self.raw[first:first + n] = raw_frames.to(self.device).float().mean(-1).reshape(n, 342)
        self.got = max(self.got, first + n)

    @torch.inference_mode()
    def step(self, start, csi):
        """csi [n,3,114,10] normalized model input of frames start..start+n-1 -> (relative [n,17,3], root [n,3], ms)."""
        T, W, dev = self.T, WINDOW, self.device
        n, rs = len(csi), min(start, T - W)
        ready = min(start + W - 1 + LAG, T - 1)
        if self.got < ready + 1:
            raise ValueError('step() needs the raw CSI up to the window end plus LAG frames')
        ms = {}
        self._sync()
        t = t0 = time.perf_counter()

        def lap(name):
            nonlocal t
            self._sync()
            now = time.perf_counter()
            ms[name] = (now - t) * 1e3
            t = now

        # adc
        while self.next_adc + W - 1 <= ready and self.next_adc + W <= T:
            self.logits.append(self.classifier(self.raw[self.next_adc:self.next_adc + W].T[None])[0].float())
            self.next_adc += W
        p = torch.softmax(torch.stack(self.logits[-self.history:]).mean(0), -1)
        keep = torch.zeros_like(p).scatter_(0, p.topk(self.topk).indices, 1.0)
        w = (p * keep)[self.actions] ** POWER / self.counts[self.actions]
        w = w / w.sum()
        lap('adc')
        # source
        x = csi.to(dev).float()[None, ..., None]
        state = self.model.backbone.encode(x)
        self.r0[start:start + n] = state.root[0, :n]
        lap('source')
        # retrieval
        hi = min(rs + W + LAG, T)
        if hi > self.cnt:
            lv = self.raw[self.cnt:hi].reshape(-1, 3, 19, 6).mean(-1).reshape(-1, 57)
            self.band[self.cnt:hi] = lv
            blk = lv.double()
            self.s1 += blk.sum(0)
            self.s2 += (blk * blk).sum(0)
            self.cnt = hi
        mu = self.s1 / self.cnt
        sd = (self.s2 / self.cnt - mu * mu).clamp_min(0).sqrt() + 1e-6
        idx = (torch.arange(W, device=dev) + rs + LAG).clamp_max(T - 1)
        z = ((self.band[idx].double() - mu) / sd).float()
        e = torch.einsum('d,mod->mo', self.enc_c(z[None])[0], self.emb)
        if self.score is None:
            self.score = e.clone()
        else:
            adv, O = rs - self.prev, e.shape[1]
            oo = torch.arange(O, device=dev)
            cand = (self.score.max(-1).values - BETA)[:, None].expand_as(self.score).clone()
            for d in range(adv - TOL, adv + TOL + 1):
                src = oo - d
                ok = (src >= 0) & (src < O)
                cand = torch.maximum(cand, self.score[:, src.clamp(0, O - 1)].masked_fill(~ok[None], -1e9))
            self.score = cand + e
        off, self.prev = self.score.argmax(-1), rs
        lap('retrieval')
        # teacher
        ci = torch.nonzero(w > 0).flatten()
        wc, oc = w[ci], off[ci]
        frames = oc[:, None] + (start - rs) + torch.arange(n, device=dev)
        clip_root = self.root[ci[:, None], oc[:, None] + torch.arange(W, device=dev)]
        clip_root = clip_root - clip_root.mean(1, keepdim=True)
        disp = torch.einsum('m,mtd->td', wc, clip_root[:, start - rs:start - rs + n])
        t_pose = torch.einsum('m,mtd->td', wc, self.pose[ci[:, None], frames]).reshape(n, 17, 3)
        t_feat = torch.einsum('m,mtd->td', wc, self.feat[ci[:, None], frames])
        f = torch.arange(start, start + n, device=dev)
        csum = torch.cat([self.r0.new_zeros((1, 3)), self.r0.cumsum(0)])
        lo = (f - (W - 1)).clamp_min(0)
        base = (csum[f + 1] - csum[lo]) / (f + 1 - lo)[:, None].float()
        t_root = base + disp * torch.tensor([0.0, 1.0, 0.0], device=dev)
        lap('teacher')
        # adapted
        out = self.model(x, None, t_pose[None], t_root[None], t_feat[None], state=state)
        relative, root = out['relative'][0], out['root'][0]
        lap('adapted')
        ms['total'] = (t - t0) * 1e3
        return relative, root, ms
