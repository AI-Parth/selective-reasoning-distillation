from PIL import Image
for i in range(3):
 img=Image.new('RGB',(5*249,2*324),'#bbbbbb')
 for j in range(10):
  im=Image.open('p-%02d.png'%(i*10+j+1))
  img.paste(im.resize((247,322)),(249*(j%5),324*(j//5)))
 img.save('sheet%d.png'%i)
