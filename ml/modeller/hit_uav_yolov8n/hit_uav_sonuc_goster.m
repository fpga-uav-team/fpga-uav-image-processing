% HIT-UAV YOLOv8n sonuçlarını MATLAB'da gösterir.
% Bu dosyayı test_sinif_sonuclari.csv ve test_tespitler.csv ile aynı klasöre koy.
% Bir test görüntüsü üzerinde kutuları çizmek için jpgKlasoru değişkenine
% HIT-UAV klasöründeki normal_xml\JPEGImages yolunu yaz.

clear; clc;

%% 1) Sınıf başına doğruluk
S = readtable('test_sinif_sonuclari.csv', 'TextType', 'string');
disp(S)
figure('Name', 'Sınıf başına mAP50');
bar(categorical(S.sinif), S.mAP50);
ylim([0 1]); ylabel('mAP50'); grid on;
title('HIT-UAV test kümesi, YOLOv8n (512 piksel, 9 epoch)');

%% 2) Bir görüntü üzerinde tespitleri çiz
jpgKlasoru = 'C:\BURAYA\HIT-UAV-Infrared-Thermal-Dataset-main\normal_xml\JPEGImages';
T = readtable('test_tespitler.csv', 'TextType', 'string');
dosyalar = unique(T.dosya);
secilen = dosyalar(1);              % başka görüntü için indeksi değiştir

if isfolder(jpgKlasoru)
    I = imread(fullfile(jpgKlasoru, secilen));
    t = T(T.dosya == secilen & T.guven >= 0.25, :);
    renk = containers.Map({'Person','Car','Bicycle','OtherVehicle'}, ...
                          {[1 0.2 0.2],[0.2 0.6 1],[0.2 1 0.2],[1 0.8 0]});
    figure('Name', secilen); imshow(I); hold on;
    for k = 1:height(t)
        w = t.x2(k) - t.x1(k); h = t.y2(k) - t.y1(k);
        rectangle('Position', [t.x1(k) t.y1(k) w h], ...
                  'EdgeColor', renk(t.sinif(k)), 'LineWidth', 1.5);
        text(t.x1(k), t.y1(k) - 4, sprintf('%s %.2f', t.sinif(k), t.guven(k)), ...
             'Color', renk(t.sinif(k)), 'FontSize', 8);
    end
    title(sprintf('%s: %d tespit', secilen, height(t)), 'Interpreter', 'none');
else
    fprintf('jpgKlasoru bulunamadı, kutuları çizmek için yolu düzelt.\n');
end
