set -eu
f=blender-4.3.2-linux-x64.tar.xz
mkdir -p final
for i in 08 15 17 26 35;do
 (a=$((10#$i * 10000000)); for u in https://mirrors.aliyun.com/blender/release https://mirrors.ocf.berkeley.edu/blender/release https://download.blender.org/release;do
 curl -fsSL --connect-timeout 6 --max-time 35 -r $a-$((a+9999999)) "$u/Blender4.3/$f?chunk=$i" -o final/p$i && [ $(stat -c%s final/p$i) = 10000000 ] && break;done) &
done
wait
for i in p??;do if [ ! -f final/$i ] || [ $(stat -c%s final/$i) != 10000000 ];then cp "$i" final/$i;fi;done
cd final; cat p?? > $f; echo "4da1c956673c0485e63054e563ee69198cc8f80d8157dd7592dffc8a6a5592e6  $f"|sha256sum -c -
tar xf "$f";ln -s blender-4.3.2-linux-x64/blender blender; ./blender --version
