"use strict";
const $ = s => document.querySelector(s);
const MODEL = {xception: "Xception (hazır)", xception_ft4_aug: "Xception (yeniden eğitilmiş)", effnb4: "EfficientNet-B4"};
const KOSUL = {original: "paylaşılmamış", whatsapp: "WhatsApp'tan geçmiş", telegram: "Telegram'dan geçmiş"};
const ADLAR = {"sahte": "İz bulundu", "emin degilim": "Belirsiz", "gercek": "İz bulunamadı"};
const SINIF = {"sahte": "sahte", "emin degilim": "emin", "gercek": "gercek"};
const RENK = {sahte: "#f0705c", emin: "#e3b04b", gercek: "#7fb2d9", yz: "#b294ec", hata: "#8a949c"};
let ref = null, secili = null;
const kayitlar = [];
const kacis = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const sayi = (x, n = 2) => x.toFixed(n).replace(".", ",");
const resim = (r, tur) => `api/resim/${r.id}/${tur}`;

async function al(yol, secenek) {
  const c = await fetch(yol, secenek);
  const j = await c.json();
  if (!c.ok) throw new Error(j.hata || "Beklenmeyen hata");
  return j;
}
const tur = r => r.kaynak?.yz ? "yz" : r.hata ? "hata" : SINIF[r.karar];
const kosul = r => r.sikistirma?.guc === "guclu" ? r.sikistirma.platform : "original";

/* ---------- gorunumler ---------- */
function goster(hangi) {
  for (const id of ["bos", "hata", "rapor", "bulgular"]) $("#" + id).hidden = id !== hangi;
  $("main").scrollTop = 0;
}
function listele() {
  $("#liste-baslik").hidden = !kayitlar.length;
  $("#liste").innerHTML = kayitlar.map((k, i) => {
    const r = k.sonuc, t = r ? tur(r) : null;
    const etiket = k.hata ? "Açılamadı" : !r ? "İnceleniyor…" : t === "yz" ? "Yapay zekâ kaydı var" : t === "hata" ? "Yüz bulunamadı" : ADLAR[r.karar];
    const kucuk = r?.resimler.includes("yuz") ? "yuz" : r?.resimler.includes("gorsel") ? "gorsel" : null;
    return `<li><button data-i="${i}" aria-current="${k === secili}" title="${kacis(k.ad)}">${kucuk ? `<img src="${resim(r, kucuk)}" alt="">` : `<div class="yok"></div>`}
      <div><b>${kacis(k.ad)}</b><span style="--r:${RENK[t] || "#8a949c"}"><i></i>${etiket}</span></div></button></li>`;
  }).join("");
}
function sec(k) {
  secili = k; listele();
  if (k.sonuc) { raporla(k.sonuc); goster("rapor"); }
  else if (k.hata) { $("#rapor").innerHTML = `<div class="blok"><h2>Görsel açılamadı</h2><p>${kacis(k.hata)}</p></div>`; goster("rapor"); }
}

/* ---------- inceleme kuyrugu ---------- */
async function kuyruk(isler) {
  const yeni = isler.map(({ad, calistir}) => ({ad, calistir}));
  kayitlar.push(...yeni); listele();
  let ilk = true;
  for (const k of yeni) {
    try {
      const r = await k.calistir();
      if (r.hata === "okunamadi") k.hata = "Dosya okunamadı. JPG, PNG ya da WEBP olmalı.";
      else k.sonuc = r;
    } catch (e) { k.hata = e.message; }
    if (ilk) { ilk = false; sec(k); } else listele();
  }
}
const dosyalar = list => kuyruk([...list].map(f => ({ad: f.name, calistir: () => al("api/incele?ad=" + encodeURIComponent(f.name), {method: "POST", body: f})})));

/* ---------- rapor ---------- */
function baslik(r) {
  const oy = r.skorlar ? Object.entries(r.skorlar).filter(([m, p]) => p > ref.esik[m]).length : 0;
  if (r.kaynak?.yz) return ["Yapay zekâ kaydı bulundu", `${kacis(r.kaynak.metin)} İmza doğrulanmadı. Modeller yalnız yüz değiştirme arar; aşağıdaki skorlar bu beyanı ne doğrular ne çürütür.`];
  if (r.hata) return ["Yüz bulunamadı", "Modeller yüz üzerinde çalışır; bu görselde incelenecek yüz bulunamadı. Dosya ve platform izleri yine de aşağıda."];
  return {
    "sahte": ["Yüz değiştirme izi bulundu", "Üç model de bu yüzün değiştirildiğini ya da oynatıldığını düşündüren izler buldu."],
    "gercek": ["Yüz değiştirme izi bulunamadı", "Üç model de iz bulmadı. Bu, görselin gerçek olduğu anlamına gelmez: modeller tanımadıkları yöntemlerle yapılan sahteleri sık kaçırıyor."],
    "emin degilim": ["Sonuç belirsiz", `Modeller anlaşamadı: ${oy} tanesi iz buldu, ${3 - oy} tanesi bulmadı. Bu görsel için karar verilmedi.`],
  }[r.karar];
}
function platformOlgusu(r) {
  const s = r.sikistirma, n = s.satirlar.length;
  if (s.guc === "guclu") return [s.ad, s.ad.includes("→") ? "Dosyada iki platformun izi birlikte var" : `Dosyadaki ${n} teknik iz ${s.ad} ile uyumlu`,
    s.ad.includes("→") ? "WhatsApp'ın sıkıştırması, Telegram'ın kodlama biçimi." : "Bu iz birleşimi testte platformdan geçmemiş 210 dosyanın hiçbirinde görülmedi."];
  if (s.guc === "zayif") return [s.ad + "?", "Yalnız dosya adı bu platformu gösteriyor", "Teknik izler uymuyor. Telefon uygulaması ya da başka bir program farklı kaydetmiş olabilir."];
  return ["Yok", "WhatsApp ya da Telegram izi bulunamadı", "Dosya paylaşılmamış ya da sonradan yeniden kaydedilmiş olabilir."];
}
function karneOlgusu(r) {
  const k = ref.karne[kosul(r)], g = k.gercek[r.karar], s = k.sahte[r.karar];
  if (r.karar === "emin degilim") return [`${g + s} / 300`, "Test görselinde de sonuç belirsiz çıktı", `${g} tanesi gerçek, ${s} tanesi sahteydi.`];
  const dogru = r.karar === "sahte" ? s : g;
  return ["%" + Math.round(100 * dogru / (g + s)), "Testte bu kararın doğru çıkma oranı", `Yarısı sahte olan 300 ${KOSUL[kosul(r)]} görselde bu karar ${g + s} kez verildi, ${dogru} tanesi doğruydu.`];
}
const olgu = ([b, k, a]) => `<div class="olgu"><dt class="${b.length > 9 ? "uzun" : ""}">${kacis(b)}</dt><dd><b>${kacis(k)}</b>${kacis(a)}</dd></div>`;

function dagilim(r, m) {
  const d = ref.dagilim[m][kosul(r)], p = r.skorlar[m], e = ref.esik[m], W = 340, H = 128, U = 26, A = H - 20, n = d.gercek.length;
  const tavan = Math.max(...d.gercek, ...d.sahte), w = W / n, y = v => Math.sqrt(v / tavan) * (A - U) / 1;
  const cubuk = (dizi, renk, kay) => dizi.map((v, i) => v ? `<rect x="${(i * w + 1 + kay * (w - 2) / 2).toFixed(1)}" y="${(A - y(v)).toFixed(1)}" width="${((w - 2) / 2).toFixed(1)}" height="${y(v).toFixed(1)}" fill="${renk}"><title>Skor ${sayi(i / n)}–${sayi((i + 1) / n)}: ${v} ${kay ? "sahte" : "gerçek"} görsel</title></rect>` : "").join("");
  const x = Math.min(W - 2, Math.max(2, p * W)), uc = x < 40 ? "start" : x > W - 40 ? "end" : "middle";
  return `<div><h3>${MODEL[m]}</h3><p>Skor <b style="color:var(--murekkep)">${sayi(p)}</b>, eşik ${sayi(e)}: ${p > e ? "iz var" : "iz yok"}</p>
  <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Test görsellerinin skor dağılımı ve bu görselin yeri">
  ${cubuk(d.gercek, "var(--gercek)", 0)}${cubuk(d.sahte, "var(--sahte)", 1)}<line x1="0" x2="${W}" y1="${A}" y2="${A}" stroke="#9aa7b1"/>
  <line x1="${e * W}" x2="${e * W}" y1="${U}" y2="${A}" stroke="#526270" stroke-dasharray="4 3"/>
  <line x1="${x}" x2="${x}" y1="17" y2="${A}" stroke="#16242f" stroke-width="3"/><path d="M${x - 6} 16h12l-6 8z" fill="#16242f"/>
  <text x="${x}" y="12" text-anchor="${uc}" font-size="12.5" font-weight="600" fill="#16242f">Bu görsel</text>
  <text x="0" y="${H - 5}" font-size="12" fill="#526270">0 iz yok</text><text x="${W}" y="${H - 5}" text-anchor="end" font-size="12" fill="#526270">1 güçlü iz</text></svg></div>`;
}
function modeller(r) {
  if (!r.skorlar) return "";
  return `<section class="blok"><h2>Modeller ne gördü?</h2><p>Çubuklar, 300 ${KOSUL[kosul(r)]} test görselinin aynı modelden aldığı skorlardır. Bu görselin mavi mi turuncu mu çubukların arasına düştüğüne bakın.</p>
  <div class="dagilim">${Object.keys(MODEL).map(m => dagilim(r, m)).join("")}</div>
  <div class="anahtar"><span><i style="background:var(--gercek)"></i>Gerçek test görselleri</span><span><i style="background:var(--sahte)"></i>Sahte test görselleri</span><span>Kesikli çizgi: karar eşiği</span><span>Çubuk boyu karekök ölçekli</span></div></section>`;
}
function platform(r) {
  const s = r.sikistirma, c = q => s.guc === "guclu" && (q === s.platform || s.ad.includes("→")) ? " secili" : "";
  const hucre = (x, q) => { const u = x[q].uyar; return `<td class="${u ? "uyar" : u === false ? "uymaz" : ""}${c(q)}"><span class="im">${u ? "✓" : u === false ? "✕" : "–"}</span>${kacis(x[q].beklenen)}</td>`; };
  return `<section class="blok"><h2>Sıkıştırma ve platform izi</h2><p>${s.guc === "guclu" ? `Dosya ${kacis(s.ad)} çıktısının izlerini taşıyor. ${s.ad.includes("→") ? "" : "Bu, en son hangi platformda yeniden kodlandığını gösterir; aynı görsel sonra başka yerde paylaşılmış olabilir."}` : "İzler WhatsApp ve Telegram çıktısıyla tam uyuşmuyor."}</p>
  <table><thead><tr><th>İz</th><th>Bu dosya</th><th class="${c("whatsapp")}">WhatsApp</th><th class="${c("telegram")}">Telegram</th></tr></thead><tbody>
  ${s.satirlar.map(x => `<tr><td>${kacis(x.ad)}</td><td class="tek"><b>${kacis(x.deger)}</b></td>${hucre(x, "whatsapp")}${hucre(x, "telegram")}</tr>`).join("")}</tbody></table></section>`;
}
function karne(r) {
  if (!r.karar || tur(r) === "yz") return "";  // karne yapay zekâ üretimi görselleri kapsamaz
  const k = ref.karne[kosul(r)], ks = ref.karne_kaynak[kosul(r)];
  const satir = (ad, alt, d) => { const n = Object.values(d).reduce((a, b) => a + b); return `<div class="satir"><span>${ad}<small>${alt}</small></span><div class="yigin">${[["sahte", "s"], ["emin degilim", "e"], ["gercek", "g"]].map(([v, c]) => d[v] ? `<div class="${c}${v === r.karar ? " bu" : ""}" style="flex:${d[v]}" title="${ADLAR[v]}: ${d[v]} / ${n}">${d[v]}</div>` : "").join("")}</div></div>`; };
  return `<section class="blok"><h2>Bu karara ne kadar güvenilir?</h2><p>Program ${KOSUL[kosul(r)]} 300 test görselinde şu kararları verdi. Bu görselin aldığı karar çerçeveli.</p>
  ${satir("Gerçek görseller", "150 görsel", k.gercek)}${satir("Sahte, bilinen yöntem", "100 görsel, FaceForensics++", ks.ffpp.sahte)}${satir("Sahte, tanınmayan yöntem", "50 görsel, Celeb-DF", ks.celebdf.sahte)}
  <div class="anahtar"><span><i style="background:#c8503f"></i>İz bulundu</span><span><i style="background:#cfd6db"></i>Belirsiz</span><span><i style="background:#2d5878"></i>İz bulunamadı</span></div></section>`;
}
function kunye(r) {
  const s = r.sikistirma, kb = r.boyut < 1048576 ? `${Math.round(r.boyut / 1024)} KB` : `${sayi(r.boyut / 1048576, 1)} MB`;
  return `<section class="blok"><h2>Dosya kimliği</h2><dl class="kunye"><dt>SHA-256</dt><dd class="mono">${r.sha256}</dd><dt>Biçim ve boyut</dt><dd>${kacis(s.bicim)}, ${s.en} × ${s.boy} piksel, ${kb}</dd>
  ${r.yuz_px ? `<dt>İncelenen yüz</dt><dd>${Math.round(r.yuz_px)} piksel genişliğinde${r.yuz_sayisi > 1 ? `; görselde ${r.yuz_sayisi} yüz var, en büyüğü incelendi` : ""}</dd>` : ""}
  <dt>Çekim bilgisi</dt><dd>${s.exif ? "EXIF var" : "Yok (silinmiş ya da hiç yazılmamış)"}</dd><dt>Yapay zekâ kaydı</dt><dd>${kacis(r.kaynak.metin)}</dd><dt>İnceleme zamanı</dt><dd>${r.zaman}</dd></dl>
  <details${document.body.dataset.baski ? " open" : ""}><summary>Kullanılan modellerin SHA-256 özetleri</summary><dl class="kunye">${Object.entries(ref.ozet).map(([m, h]) => `<dt>${MODEL[m]}</dt><dd class="mono">${h}</dd>`).join("")}</dl></details></section>`;
}
function sinirlar(r) {
  return `<section class="blok"><h2>Değerlendirirken dikkat</h2><ul>
  <li>Yalnız yüz değiştirme ve yüz oynatma aranır. Yapay zekâyla baştan üretilen ya da düzenlenen görseller kapsam dışıdır.</li>
  <li>Doğruluk oranları yarısı sahte olan bir test setinden gelir. Sahtelerin nadir olduğu yerde "iz bulundu" kararı daha sık yanılır.</li>
  ${r.resimler.includes("harita") ? "<li>Isı haritası kaba bir ipucudur. Yüzün yarısı değiştirilen denemede doğru yarıyı %54–79 oranında gösterdi; rastgele tahmin %50 olurdu.</li>" : ""}
  <li>Bu rapor uzman incelemesine yardımcı bir ön değerlendirmedir, tek başına delil sayılmaz.</li></ul></section>`;
}
function raporla(r) {
  const [b, m] = baslik(r), t = tur(r), oy = r.skorlar && Object.entries(r.skorlar).filter(([a, p]) => p > ref.esik[a]).length;
  const olgular = [];
  if (r.skorlar) olgular.push([`${oy} / 3`, "Model iz buldu", Object.entries(r.skorlar).map(([a, p]) => `${{xception: "Xception", xception_ft4_aug: "yeniden eğitilmiş Xception", effnb4: "EfficientNet"}[a]} ${sayi(p)}`).join(", ") + "."]);
  olgular.push(platformOlgusu(r));
  if (r.karar && t !== "yz") olgular.push(karneOlgusu(r));
  const gor = [["gorsel", "Görsel"], ["yuz", "İncelenen yüz"], ["harita", "Isı haritası"], ["ela", "ELA"]].filter(([a]) => r.resimler.includes(a));
  $("#rapor").innerHTML = `<div class="ust"><div><strong class="yalniz-baski">Görsel inceleme raporu<br></strong><b>${kacis(r.ad)}</b> · ${r.zaman}</div><button class="ikinci" id="pdf">PDF olarak kaydet</button></div>
  <div class="kapak k-${t}"><div class="sahne"><div class="sekme">${gor.map(([a, ad]) => `<button data-g="${a}">${ad}</button>`).join("")}<span class="bosluk"></span><button data-z="0">Sığdır</button><button data-z="0.7" aria-label="Uzaklaştır">−</button><button data-z="1.4" aria-label="Yakınlaştır">+</button><button data-z="tam" title="Tam ekran" aria-label="Tam ekran">⛶</button></div>
  <div class="alan"><div class="tuval"></div></div><p></p></div>
  <div class="karar"><div class="dev">${b}</div><p>${m}</p><div class="baski">${gor.filter(([a]) => a !== "ela").map(([a, ad]) => `<figure><img src="${resim(r, a)}"><figcaption>${ad}</figcaption></figure>`).join("")}</div><dl class="olgular">${olgular.map(olgu).join("")}</dl></div></div>
  ${modeller(r)}${karne(r)}<div class="cift">${platform(r)}${kunye(r)}</div>${sinirlar(r)}`;
  if (!document.body.dataset.baski) sahne(r, gor[0][0]);
  $("#pdf").onclick = () => pdf(r);
}
async function pdf(r) {
  const d = $("#pdf"); d.disabled = true; d.textContent = "PDF hazırlanıyor…";
  try {
    const c = await fetch("api/pdf/" + r.id);
    if (!c.ok) throw new Error((await c.json()).hata);
    const a = document.createElement("a"); a.href = URL.createObjectURL(await c.blob()); a.download = r.ad.replace(/\.[^.]+$/, "") + "_rapor.pdf"; a.click();
    d.textContent = "PDF indirildi";
  } catch (e) { d.textContent = "PDF kaydedilemedi: " + e.message; }
  d.disabled = false;
}

/* ---------- yakinlastirmali gorsel ---------- */
const NOTLAR = {gorsel: "Çerçeve, modellerin incelediği yüzü gösterir. Tekerlekle yakınlaştırın, sürükleyerek kaydırın.",
  yuz: "Modellere verilen 256 × 256 piksellik hizalanmış yüz.",
  harita: "Kırmızı bölgeler, iz bulan modellerin kararını en çok etkileyen yerler. Kaba bir ipucudur, değişikliğin yerini kanıtlamaz.",
  ela: "Hata düzeyi analizi: yeniden sıkıştırma farkı büyütülmüş hâlde. Karara katılmaz; paylaşılmış görsellerde anlamı sınırlıdır."};
function sahne(r, ilk) {
  const kap = $(".sahne"), alan = $(".alan"), tuval = $(".tuval"); let o = 1, x = 0, y = 0, en = 1, boy = 1, sigdik = true, su = null;
  const ciz = () => { tuval.style.transform = `translate(${x}px,${y}px) scale(${o})`; const i = tuval.querySelector("img"); if (i) i.style.imageRendering = o >= 4 ? "pixelated" : "auto"; const c = tuval.querySelector("polygon"); if (c) c.setAttribute("stroke-width", 2.5 / o); };
  const sigdir = () => { o = Math.min(alan.clientWidth / en, alan.clientHeight / boy, 3); x = (alan.clientWidth - en * o) / 2; y = (alan.clientHeight - boy * o) / 2; sigdik = true; ciz(); };
  const yak = (k, cx = alan.clientWidth / 2, cy = alan.clientHeight / 2) => { const n = Math.min(30, Math.max(.05, o * k)); x = cx - (cx - x) * n / o; y = cy - (cy - y) * n / o; o = n; sigdik = false; ciz(); };
  const ac = g => {
    kap.querySelectorAll("[data-g]").forEach(b => b.setAttribute("aria-pressed", b.dataset.g === g)); kap.querySelector("p").textContent = g === "gorsel" && !r.kose ? "Tekerlekle yakınlaştırın, sürükleyerek kaydırın." : NOTLAR[g];
    const i = new Image(); i.alt = ""; i.draggable = false;
    i.onload = () => { en = i.naturalWidth; boy = i.naturalHeight; tuval.replaceChildren(i);
      if (g === "gorsel" && r.kose) tuval.insertAdjacentHTML("beforeend", `<svg width="${en}" height="${boy}"><polygon points="${r.kose.map(p => p.join()).join(" ")}" fill="none" stroke="#ffd34d"/></svg>`); sigdir(); };
    i.src = resim(r, g);
  };
  kap.querySelectorAll("[data-g]").forEach(b => b.onclick = () => ac(b.dataset.g));
  kap.querySelectorAll("[data-z]").forEach(b => b.onclick = () => b.dataset.z === "tam" ? (document.fullscreenElement ? document.exitFullscreen() : kap.requestFullscreen()) : b.dataset.z === "0" ? sigdir() : yak(+b.dataset.z));
  alan.onwheel = e => { e.preventDefault(); const k = alan.getBoundingClientRect(); yak(e.deltaY < 0 ? 1.2 : 1 / 1.2, e.clientX - k.left, e.clientY - k.top); };
  alan.onpointerdown = e => { su = [e.clientX - x, e.clientY - y]; alan.setPointerCapture(e.pointerId); };
  alan.onpointermove = e => { if (su) { x = e.clientX - su[0]; y = e.clientY - su[1]; sigdik = false; ciz(); } };
  alan.onpointerup = alan.onpointercancel = () => { su = null; }; alan.ondblclick = sigdir;
  new ResizeObserver(() => sigdik && sigdir()).observe(alan); ac(ilk);
}

/* ---------- baslangic ---------- */
$("#ekle").onclick = $("#birak").onclick = () => ref && $("#dosya").click();
$("#dosya").onchange = e => { dosyalar(e.target.files); e.target.value = ""; };
$("#liste").onclick = e => { const b = e.target.closest("button"); if (b) sec(kayitlar[b.dataset.i]); };
const anaSayfa = () => { if (!ref) return; secili = null; listele(); goster("bos"); };
$("#git-ana").onclick = $("#marka").onclick = anaSayfa;
$("#marka").onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); anaSayfa(); } };
$("#git-bulgular").onclick = () => { secili = null; listele(); goster("bulgular"); };
let derin = 0;
addEventListener("dragenter", e => { e.preventDefault(); derin++; $("#surukle").hidden = !ref; });
addEventListener("dragleave", () => { if (--derin <= 0) $("#surukle").hidden = true; });
addEventListener("dragover", e => e.preventDefault());
addEventListener("drop", e => { e.preventDefault(); derin = 0; $("#surukle").hidden = true; if (ref && e.dataTransfer.files.length) dosyalar(e.dataTransfer.files); });

(async () => {
  if (window.VERI) {
    document.body.dataset.baski = 1; document.title = "Görsel inceleme raporu";
    ref = VERI.ref; raporla(VERI.sonuc); goster("rapor"); return;
  }
  new EventSource("api/yasam");
  let d;
  while ((d = await al("api/durum")).durum === "yukleniyor") await new Promise(c => setTimeout(c, 300));
  if (d.durum === "hata") {
    $("#hata-metin").textContent = (/Application Control|denetim/i.test(d.hata) ? "Windows uygulama denetimi bir program dosyasını engelledi. " : "") + d.hata;
    $("#ekle").textContent = "Kullanılamıyor"; return goster("hata");
  }
  ref = await al("api/referans");
  $("#uyg-auc").innerHTML = Object.entries(ref.auc).map(([m, a]) => `${MODEL[m]} <b>${sayi(a.original, 3)} / ${sayi(a.whatsapp, 3)} / ${sayi(a.telegram, 3)}</b>`).join("; ") + " (orijinal / WhatsApp / Telegram, AUC).";
  $("#ekle").disabled = false; $("#ekle").textContent = "Görsel seç"; $("#ornekler").hidden = !d.ornek.length;
  $("#ornekler").onclick = () => {  // zaten acilmis ornek ikinci kez eklenmez
    const yeni = d.ornek.filter(ad => !kayitlar.some(k => k.ad === ad));
    if (yeni.length) kuyruk(yeni.map(ad => ({ad, calistir: () => al("api/ornek/" + encodeURIComponent(ad))})));
    else sec(kayitlar.find(k => k.ad === d.ornek[0]));
  };
  if (d.ilk.length) kuyruk(d.ilk.map((ad, i) => ({ad, calistir: () => al("api/ilk/" + i)})));
})();
