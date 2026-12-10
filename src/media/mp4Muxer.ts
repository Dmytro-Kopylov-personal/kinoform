// Pure TypeScript ISO BMFF (ISO/IEC 14496-12) MP4 Muxer with +faststart layout.
//
// Produces a standards-compliant, immediately seekable .mp4 file with `moov` placed
// BEFORE `mdat` (matching Chapter 01's exact box hierarchy):
//
//   ftyp (isom / iso2 / avc1 / mp41)
//   moov
//     ├── mvhd (movie header, timescale = 90000)
//     └── trak
//          ├── tkhd (track header, display width/height)
//          └── mdia
//               ├── mdhd (media header, timescale = 90000)
//               ├── hdlr ('vide')
//               └── minf
//                    ├── vmhd
//                    ├── dinf -> dref -> url
//                    └── stbl
//                         ├── stsd (avc1 + avcC  OR  vp09 + vpcC)
//                         ├── stts (sample decoding durations)
//                         ├── stss (IDR sync sample indices)
//                         ├── stsc (1 chunk containing all samples)
//                         ├── stsz (per-sample byte sizes)
//                         └── stco (32-bit chunk offset pointing directly into mdat payload)
//   mdat (concatenated compressed sample payloads)

export interface MuxedSample {
  data: Uint8Array;
  isKey: boolean;
  timestampUs: number;
  durationUs: number;
}

const TIMESCALE = 90_000; // Standard 90 kHz video clock (divisible by 24, 25, 30, 50, 60 fps)

function strBytes(s: string): Uint8Array {
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i) & 0xff;
  return out;
}

function concatBytes(parts: readonly Uint8Array[]): Uint8Array {
  let total = 0;
  for (const p of parts) total += p.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

function box(type: string, ...payloads: Uint8Array[]): Uint8Array {
  const body = concatBytes(payloads);
  const out = new Uint8Array(8 + body.byteLength);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, out.byteLength, false);
  out.set(strBytes(type), 4);
  out.set(body, 8);
  return out;
}

function fullBox(type: string, version: number, flags: number, ...payloads: Uint8Array[]): Uint8Array {
  const hdr = new Uint8Array(4);
  hdr[0] = version & 0xff;
  hdr[1] = (flags >> 16) & 0xff;
  hdr[2] = (flags >> 8) & 0xff;
  hdr[3] = flags & 0xff;
  return box(type, hdr, ...payloads);
}

function u32(v: number): Uint8Array {
  const b = new Uint8Array(4);
  new DataView(b.buffer).setUint32(0, v >>> 0, false);
  return b;
}

function u16(v: number): Uint8Array {
  const b = new Uint8Array(2);
  new DataView(b.buffer).setUint16(0, v & 0xffff, false);
  return b;
}

function fixed16_16(v: number): Uint8Array {
  return u32(Math.round(v * 65536));
}

function identityMatrix(): Uint8Array {
  return concatBytes([
    u32(0x00010000), u32(0), u32(0),
    u32(0), u32(0x00010000), u32(0),
    u32(0), u32(0), u32(0x40000000),
  ]);
}

function buildFtyp(isVp9: boolean): Uint8Array {
  return box(
    'ftyp',
    strBytes('isom'),
    u32(0x00000200),
    strBytes('isom'),
    strBytes('iso2'),
    strBytes(isVp9 ? 'vp09' : 'avc1'),
    strBytes('mp41'),
  );
}

function parseVp9VpcC(codec: string): Uint8Array {
  // Parse vp09.PP.LL.DD (profile, level, bitDepth) into ISO BMFF vpcC v1 payload (8 bytes)
  const parts = codec.split('.');
  const profile = Number.parseInt(parts[1] ?? '00', 10);
  const level = Number.parseInt(parts[2] ?? '41', 10);
  const bitDepth = Number.parseInt(parts[3] ?? '08', 10);
  const safeProfile = Number.isFinite(profile) ? profile & 0xff : 0;
  const safeLevel = Number.isFinite(level) ? level & 0xff : 41;
  const safeDepth = Number.isFinite(bitDepth) ? bitDepth & 0x0f : 8;
  // bitDepth (4b) | chromaSubsampling=0 (3b) | videoFullRangeFlag=0 (1b)
  const depthChromaRange = (safeDepth << 4) & 0xf0;
  return new Uint8Array([safeProfile, safeLevel, depthChromaRange, 0x01, 0x01, 0x01, 0x00, 0x00]);
}

function buildStsd(
  width: number,
  height: number,
  codec: string,
  description: Uint8Array | null,
): Uint8Array {
  const isVp9 = codec.startsWith('vp09');
  const sampleEntryType = isVp9 ? 'vp09' : 'avc1';

  if (!isVp9 && (!description || description.byteLength === 0)) {
    throw new Error('Missing H.264 avcC decoderConfig.description from VideoEncoder.');
  }

  // VisualSampleEntry fixed fields (78 bytes after 8-byte box header)
  const reserved6 = new Uint8Array(6);
  const preDefined16 = new Uint8Array(16);
  const compressorName = new Uint8Array(32);
  compressorName[0] = 8;
  compressorName.set(strBytes('Kinoform'), 1);

  const codecConfigBox = isVp9
    ? fullBox(
        'vpcC',
        1,
        0,
        description && description.byteLength > 0 ? description : parseVp9VpcC(codec),
      )
    : box('avcC', description!);

  const visualEntry = box(
    sampleEntryType,
    reserved6,
    u16(1), // data_reference_index
    preDefined16,
    u16(width),
    u16(height),
    fixed16_16(72), // horizresolution
    fixed16_16(72), // vertresolution
    u32(0), // reserved
    u16(1), // frame_count
    compressorName,
    u16(0x0018), // depth
    u16(0xffff), // pre_defined = -1
    codecConfigBox,
  );

  return fullBox('stsd', 0, 0, u32(1), visualEntry);
}

function buildMoov(
  width: number,
  height: number,
  codec: string,
  description: Uint8Array | null,
  samples: readonly MuxedSample[],
  mdatPayloadOffset: number,
): Uint8Array {
  const durationsTicks: number[] = [];
  let totalTicks = 0;

  for (let i = 0; i < samples.length; i++) {
    let durUs = samples[i].durationUs;
    if (i + 1 < samples.length) {
      const delta = samples[i + 1].timestampUs - samples[i].timestampUs;
      if (delta > 0) durUs = delta;
    }
    const ticks = Math.max(1, Math.round((durUs * TIMESCALE) / 1_000_000));
    durationsTicks.push(ticks);
    totalTicks += ticks;
  }

  // Run-length encode stts entries
  const sttsRuns: Array<{ count: number; delta: number }> = [];
  for (const d of durationsTicks) {
    const last = sttsRuns[sttsRuns.length - 1];
    if (last && last.delta === d) {
      last.count += 1;
    } else {
      sttsRuns.push({ count: 1, delta: d });
    }
  }
  const sttsBody = new Uint8Array(4 + sttsRuns.length * 8);
  const sttsDv = new DataView(sttsBody.buffer);
  sttsDv.setUint32(0, sttsRuns.length, false);
  for (let i = 0; i < sttsRuns.length; i++) {
    sttsDv.setUint32(4 + i * 8, sttsRuns[i].count, false);
    sttsDv.setUint32(8 + i * 8, sttsRuns[i].delta, false);
  }
  const stts = fullBox('stts', 0, 0, sttsBody);

  // Sync sample table (1-based indices of IDR keyframes)
  const syncIndices: number[] = [];
  for (let i = 0; i < samples.length; i++) {
    if (samples[i].isKey) syncIndices.push(i + 1);
  }
  const stssBody = new Uint8Array(4 + syncIndices.length * 4);
  const stssDv = new DataView(stssBody.buffer);
  stssDv.setUint32(0, syncIndices.length, false);
  for (let i = 0; i < syncIndices.length; i++) {
    stssDv.setUint32(4 + i * 4, syncIndices[i], false);
  }
  const stss = fullBox('stss', 0, 0, stssBody);

  // Sample-to-chunk: single contiguous chunk in mdat holding all samples
  const stsc = fullBox('stsc', 0, 0, u32(1), u32(1), u32(samples.length), u32(1));

  // Per-sample byte sizes
  const stszBody = new Uint8Array(8 + samples.length * 4);
  const stszDv = new DataView(stszBody.buffer);
  stszDv.setUint32(0, 0, false); // variable sample size
  stszDv.setUint32(4, samples.length, false);
  for (let i = 0; i < samples.length; i++) {
    stszDv.setUint32(8 + i * 4, samples[i].data.byteLength, false);
  }
  const stsz = fullBox('stsz', 0, 0, stszBody);

  // Chunk offset pointing directly to the first byte of mdat payload
  const stco = fullBox('stco', 0, 0, u32(1), u32(mdatPayloadOffset));

  const stsd = buildStsd(width, height, codec, description);
  const stblChildren =
    syncIndices.length > 0
      ? [stsd, stts, stss, stsc, stsz, stco]
      : [stsd, stts, stsc, stsz, stco];
  const stbl = box('stbl', ...stblChildren);

  const urlBox = fullBox('url ', 0, 1); // self-contained media flag
  const dref = fullBox('dref', 0, 0, u32(1), urlBox);
  const dinf = box('dinf', dref);
  const vmhd = fullBox('vmhd', 0, 1, new Uint8Array(8));
  const minf = box('minf', vmhd, dinf, stbl);

  const mdhd = fullBox(
    'mdhd',
    0,
    0,
    u32(0), // creation_time
    u32(0), // modification_time
    u32(TIMESCALE),
    u32(totalTicks),
    u16(0x55c4), // 'und' language
    u16(0),
  );

  const hdlr = fullBox(
    'hdlr',
    0,
    0,
    u32(0),
    strBytes('vide'),
    new Uint8Array(12),
    strBytes('Kinoform Video\0'),
  );

  const mdia = box('mdia', mdhd, hdlr, minf);

  const tkhd = fullBox(
    'tkhd',
    0,
    0x000003, // track_enabled | track_in_movie
    u32(0),
    u32(0),
    u32(1), // track_ID
    u32(0),
    u32(totalTicks),
    new Uint8Array(8),
    u16(0),
    u16(0),
    u16(0),
    u16(0),
    identityMatrix(),
    fixed16_16(width),
    fixed16_16(height),
  );

  const trak = box('trak', tkhd, mdia);

  const mvhd = fullBox(
    'mvhd',
    0,
    0,
    u32(0),
    u32(0),
    u32(TIMESCALE),
    u32(totalTicks),
    fixed16_16(1), // rate = 1.0
    u16(0x0100), // volume = 1.0
    new Uint8Array(10),
    identityMatrix(),
    new Uint8Array(24),
    u32(2), // next_track_ID
  );

  return box('moov', mvhd, trak);
}

/**
 * Muxes WebCodecs EncodedVideoChunk payloads into a +faststart ISO BMFF MP4 Uint8Array.
 * Uses a two-pass offset solve so `moov` sits immediately after `ftyp`, before `mdat`.
 */
export function muxToMp4(options: {
  width: number;
  height: number;
  codec: string;
  description: Uint8Array | null;
  samples: readonly MuxedSample[];
}): Uint8Array {
  const { width, height, codec, description, samples } = options;
  const ftyp = buildFtyp(codec.startsWith('vp09'));

  // Pass 1: measure moov byte length with placeholder chunk offset = 0
  const moovDry = buildMoov(width, height, codec, description, samples, 0);
  const mdatPayloadOffset = ftyp.byteLength + moovDry.byteLength + 8;

  // Pass 2: rebuild moov with exact stco offset into mdat
  const moov = buildMoov(width, height, codec, description, samples, mdatPayloadOffset);

  // Assemble mdat (guard against 32-bit ISO BMFF box/stco size overflow)
  let payloadTotal = 0;
  for (const s of samples) payloadTotal += s.data.byteLength;
  if (mdatPayloadOffset > 0xffffffff || 8 + payloadTotal > 0xffffffff) {
    throw new Error('MP4 recording exceeds 32-bit ISO BMFF box size limit (4 GiB).');
  }
  const mdat = new Uint8Array(8 + payloadTotal);
  const mdatDv = new DataView(mdat.buffer);
  mdatDv.setUint32(0, mdat.byteLength, false);
  mdat.set(strBytes('mdat'), 4);
  let cursor = 8;
  for (const s of samples) {
    mdat.set(s.data, cursor);
    cursor += s.data.byteLength;
  }

  return concatBytes([ftyp, moov, mdat]);
}
