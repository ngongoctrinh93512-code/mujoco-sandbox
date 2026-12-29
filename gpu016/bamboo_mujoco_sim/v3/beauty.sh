set -e
for params in 'wide 800' 'air 720' 'load 900' 'valley 968' 'slope 636' 'wide 1030';do
  bash render.sh $params 1920 12 9500 &
  if [ "$(jobs -pr|wc -l)" -ge 2 ];then wait -n;fi
done
wait
