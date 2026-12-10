// Pure TypeScript ISO BMFF (ISO/IEC 14496-12) MP4 Demuxer for WebCodecs VideoDecoder.
//
// Parses `ftyp`, `moov -> trak -> mdia -> (mdhd, hdlr, minf -> stbl -> stsd/stts/ctts/stss/stsc/stsz/stco/co64)`
// and `mdat` directly with DataView — zero external dependencies, matching Monograph Chapter 01.

export interface Mp4Sample {
  index: number;
  offset: number;
  size: number;
  dtsUs: number;
  ptsUs: number;
  durationUs: number;
  isKey: boolean;
}

export interface DemuxedMp4Track {
  codec: string;
  width: number;
  height: number;
  timescale: number;
  description: Uint8Array | null;
  samples: Mp4Sample[];
  faststart: boolean;
  moovOffset: number;
  mdatOffset: number;
  data: Uint8Array;
}

interface RawBox {
  type: string;
  start: number;
  dataStart: number;
  end: number;
}

function readFourCC(bytes: Uint8Array, offset: number): string {
  return String.fromCharCode(
    bytes[offset],
    bytes[offset + 1],
    bytes[offset + 2],
    bytes[offset + 3],
  );
}

function scanBoxes(bytes: Uint8Array, start: number, end: number): RawBox[] {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const boxes: RawBox[] = [];
  let pos = start;
  while (pos + 8 <= end) {
    let size = dv.getUint32(pos, false);
    const type = readFourCC(bytes, pos + 4);
    let headerSize = 8;
    if (size === 1) {
      if (pos + 16 > end) break;
      const hi = dv.getUint32(pos + 8, false);
      const lo = dv.getUint32(pos + 12, false);
      size = hi * 4294967296 + lo;
      headerSize = 16;
    } else if (size === 0) {
      size = end - pos;
    }
    if (size < headerSize || pos + size > end) break;
    boxes.push({
      type,
      start: pos,
      dataStart: pos + headerSize,
      end: pos + size,
    });
    pos += size;
  }
  return boxes;
}

function findChild(bytes: Uint8Array, parent: RawBox, type: string): RawBox | null {
  for (const child of scanBoxes(bytes, parent.dataStart, parent.end)) {
    if (child.type === type) return child;
  }
  return null;
}

function hex2(n: number): string {
  return (n & 0xff).toString(16).padStart(2, '0');
}

export function demuxMp4Video(buffer: ArrayBuffer): DemuxedMp4Track {
  const bytes = new Uint8Array(buffer);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const top = scanBoxes(bytes, 0, bytes.byteLength);

  const moov = top.find((b) => b.type === 'moov');
  const mdat = top.find((b) => b.type === 'mdat');
  if (!moov) {
    throw new Error('No moov box found in MP4 file.');
  }

  const traks = scanBoxes(bytes, moov.dataStart, moov.end).filter((b) => b.type === 'trak');
  for (const trak of traks) {
    const mdia = findChild(bytes, trak, 'mdia');
    if (!mdia) continue;
    const hdlr = findChild(bytes, mdia, 'hdlr');
    if (!hdlr || hdlr.dataStart + 12 > hdlr.end) continue;
    const handlerType = readFourCC(bytes, hdlr.dataStart + 8);
    if (handlerType !== 'vide') continue;

    // mdhd: timescale
    const mdhd = findChild(bytes, mdia, 'mdhd');
    let timescale = 90_000;
    if (mdhd) {
      const version = bytes[mdhd.dataStart];
      const tsOffset = version === 1 ? mdhd.dataStart + 20 : mdhd.dataStart + 12;
      if (tsOffset + 4 <= mdhd.end) {
        timescale = dv.getUint32(tsOffset, false) || 90_000;
      }
    }

    const minf = findChild(bytes, mdia, 'minf');
    const stbl = minf ? findChild(bytes, minf, 'stbl') : null;
    if (!stbl) continue;

    const stsd = findChild(bytes, stbl, 'stsd');
    const stts = findChild(bytes, stbl, 'stts');
    const ctts = findChild(bytes, stbl, 'ctts');
    const stss = findChild(bytes, stbl, 'stss');
    const stsc = findChild(bytes, stbl, 'stsc');
    const stsz = findChild(bytes, stbl, 'stsz');
    const stco = findChild(bytes, stbl, 'stco');
    const co64 = findChild(bytes, stbl, 'co64');
    if (!stsd || !stts || !stsc || !stsz || (!stco && !co64)) {
      continue;
    }

    // Parse VisualSampleEntry inside stsd (FullBox: 4B version/flags + 4B entryCount)
    const entries = scanBoxes(bytes, stsd.dataStart + 8, stsd.end);
    const entry = entries[0];
    if (!entry || entry.dataStart + 78 > entry.end) continue;

    const width = dv.getUint16(entry.dataStart + 24, false);
    const height = dv.getUint16(entry.dataStart + 26, false);
    const childBoxes = scanBoxes(bytes, entry.dataStart + 78, entry.end);

    let codec = 'avc1.640028';
    let description: Uint8Array | null = null;
    const avcC = childBoxes.find((b) => b.type === 'avcC');
    const hvcC = childBoxes.find((b) => b.type === 'hvcC');
    const vpcC = childBoxes.find((b) => b.type === 'vpcC');
    const av1C = childBoxes.find((b) => b.type === 'av1C');

    if (avcC && avcC.dataStart + 4 <= avcC.end) {
      description = bytes.slice(avcC.dataStart, avcC.end);
      codec = `avc1.${hex2(description[1])}${hex2(description[2])}${hex2(description[3])}`;
    } else if (hvcC && hvcC.dataStart + 13 <= hvcC.end) {
      description = bytes.slice(hvcC.dataStart, hvcC.end);
      const profile = description[1] & 0x1f;
      const tier = (description[1] & 0x20) ? 'H' : 'L';
      const level = description[12];
      codec = `hvc1.${profile}.4.${tier}${level}.B0`;
    } else if (vpcC && vpcC.dataStart + 8 <= vpcC.end) {
      // FullBox: skip 4B version/flags
      const payload = bytes.slice(vpcC.dataStart + 4, vpcC.end);
      description = payload;
      const profile = String(payload[0]).padStart(2, '0');
      const level = String(payload[1]).padStart(2, '0');
      const depth = String((payload[2] >> 4) & 0x0f).padStart(2, '0');
      codec = `vp09.${profile}.${level}.${depth}`;
    } else if (av1C && av1C.dataStart + 4 <= av1C.end) {
      description = bytes.slice(av1C.dataStart, av1C.end);
      const profile = (description[1] >> 5) & 0x07;
      const level = description[1] & 0x1f;
      codec = `av01.${profile}.${String(level).padStart(2, '0')}M.08`;
    }

    // stsz: sample sizes
    const fixedSize = dv.getUint32(stsz.dataStart + 4, false);
    const sampleCount = dv.getUint32(stsz.dataStart + 8, false);
    const sizes = new Uint32Array(sampleCount);
    if (fixedSize > 0) {
      sizes.fill(fixedSize);
    } else {
      for (let i = 0; i < sampleCount; i++) {
        sizes[i] = dv.getUint32(stsz.dataStart + 12 + i * 4, false);
      }
    }

    // stco / co64: chunk offsets
    const chunkOffsets: number[] = [];
    if (stco) {
      const count = dv.getUint32(stco.dataStart + 4, false);
      for (let i = 0; i < count; i++) {
        chunkOffsets.push(dv.getUint32(stco.dataStart + 8 + i * 4, false));
      }
    } else if (co64) {
      const count = dv.getUint32(co64.dataStart + 4, false);
      for (let i = 0; i < count; i++) {
        const hi = dv.getUint32(co64.dataStart + 8 + i * 8, false);
        const lo = dv.getUint32(co64.dataStart + 12 + i * 8, false);
        chunkOffsets.push(hi * 4294967296 + lo);
      }
    }

    // stsc: sample-to-chunk runs -> per-sample byte offset
    const stscCount = dv.getUint32(stsc.dataStart + 4, false);
    const stscEntries: Array<{ firstChunk: number; samplesPerChunk: number }> = [];
    for (let i = 0; i < stscCount; i++) {
      stscEntries.push({
        firstChunk: dv.getUint32(stsc.dataStart + 8 + i * 12, false),
        samplesPerChunk: dv.getUint32(stsc.dataStart + 12 + i * 12, false),
      });
    }
    const sampleOffsets = new Float64Array(sampleCount);
    let sampleIdx = 0;
    for (let c = 0; c < chunkOffsets.length && sampleIdx < sampleCount; c++) {
      const chunkNum1 = c + 1;
      let spc = stscEntries[0]?.samplesPerChunk ?? 1;
      for (let r = stscEntries.length - 1; r >= 0; r--) {
        if (chunkNum1 >= stscEntries[r].firstChunk) {
          spc = stscEntries[r].samplesPerChunk;
          break;
        }
      }
      let curOff = chunkOffsets[c];
      for (let j = 0; j < spc && sampleIdx < sampleCount; j++) {
        sampleOffsets[sampleIdx] = curOff;
        curOff += sizes[sampleIdx];
        sampleIdx += 1;
      }
    }

    // stts: decoding durations
    const sttsCount = dv.getUint32(stts.dataStart + 4, false);
    const durations = new Uint32Array(sampleCount);
    let tIdx = 0;
    for (let i = 0; i < sttsCount && tIdx < sampleCount; i++) {
      const count = dv.getUint32(stts.dataStart + 8 + i * 8, false);
      const delta = dv.getUint32(stts.dataStart + 12 + i * 8, false);
      for (let j = 0; j < count && tIdx < sampleCount; j++) {
        durations[tIdx++] = delta;
      }
    }

    // ctts: composition time offsets (for B-frame PTS = DTS + ctts)
    const cttsOffsets = new Int32Array(sampleCount);
    if (ctts) {
      const version = bytes[ctts.dataStart];
      const count = dv.getUint32(ctts.dataStart + 4, false);
      let cIdx = 0;
      for (let i = 0; i < count && cIdx < sampleCount; i++) {
        const sc = dv.getUint32(ctts.dataStart + 8 + i * 8, false);
        const off =
          version === 1
            ? dv.getInt32(ctts.dataStart + 12 + i * 8, false)
            : dv.getUint32(ctts.dataStart + 12 + i * 8, false);
        for (let j = 0; j < sc && cIdx < sampleCount; j++) {
          cttsOffsets[cIdx++] = off;
        }
      }
    }

    // stss: sync (IDR) sample set (if omitted, every sample is a sync sample)
    const syncSet = new Set<number>();
    if (stss) {
      const count = dv.getUint32(stss.dataStart + 4, false);
      for (let i = 0; i < count; i++) {
        syncSet.add(dv.getUint32(stss.dataStart + 8 + i * 4, false) - 1);
      }
    }

    const samples: Mp4Sample[] = [];
    let dtsTicks = 0;
    for (let i = 0; i < sampleCount; i++) {
      const dur = durations[i] || 1;
      const ptsTicks = dtsTicks + cttsOffsets[i];
      samples.push({
        index: i,
        offset: sampleOffsets[i],
        size: sizes[i],
        dtsUs: Math.round((dtsTicks * 1_000_000) / timescale),
        ptsUs: Math.round((ptsTicks * 1_000_000) / timescale),
        durationUs: Math.round((dur * 1_000_000) / timescale),
        isKey: stss ? syncSet.has(i) : true,
      });
      dtsTicks += dur;
    }

    return {
      codec,
      width,
      height,
      timescale,
      description,
      samples,
      faststart: mdat ? moov.start < mdat.start : true,
      moovOffset: moov.start,
      mdatOffset: mdat?.start ?? -1,
      data: bytes,
    };
  }

  throw new Error('No supported video track found inside MP4 container.');
}
