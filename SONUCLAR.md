# Sonuçlar (2026-12-24)

Veri: TradingView günlük, 633 sembol. Evren: her gün TL hacmine göre ilk 100. 2 pozisyon, maliyet 0, sinyal günü kapanışında işlem.
Seçim yalnız 2012-2023 ile yapıldı; 2024-2026 adaylar sabitlendikten sonra bir kez açıldı.
Arama: 258.390 kombinasyon (tarama.py) + 269.868 evrimsel (ara.py).

| Aday | 2012-23 yıllık / düşüş | 2024-26 yıllık / düşüş | Sonuç |
|---|---|---|---|
| A: RSI7>60 momentum | %60 / -14 | -%5 / -42 | çöktü |
| B: SMA5/20 kesişim | %66 / -24 | %37 / -28 (ertesi açılış %34 / -31) | ayakta, mevduatın altında |
| C: Bollinger üst kırılım | %63 / -32 | %3 / -41 | çöktü |

XU100 2024/25/26: %32 / %15 / -%1.

## B kuralları
Giriş (hepsi): SMA5, SMA20'yi yukarı keser; gün yükselişte; kapanış > SMA200; SMA100 20 gün öncesinden yüksek; XU100 > SMA50.
Birden çok aday: 60 günlük getirisi en yüksek olan.
Çıkış (ilki): kapanış < SMA10; kapanış <= alış - 1.5 ATR; kapanış <= en yüksek kapanış - 3 ATR; gün içi alış + 6 ATR (limit satış).
Taban kilidinde satılamaz, tavan kilidinde alınamaz.

## Sınırlar
- Borsadan çıkan hisseler veride yok (iyimser sapma).
- Temettü hariç; günlük %25 üstü sıçramalar nötrlendi.
- B: 2024-26'da en iyi 10 işlem çıkarılınca sonuç zarara döner; 3/4 pozisyonda yıllık %20/%12.

## Tekrar çalıştırma
python tarama.py && python ara.py 1 && python sec.py && python dogrula.py

## Boştaki nakit (B, yaklaşık hesap)
B'de sermaye ortalama %55 yatırımda. Boş kısım yıllık net %35 / %40 / %45 faiz alırsa 2024-26 yıllık: %57 / %59 / %62.
Faiz oranı varsayımdır; yıl yıl gerçek oranlarla henüz hesaplanmadı. 2026 tek başına %27-32 (mevduatın altında).
