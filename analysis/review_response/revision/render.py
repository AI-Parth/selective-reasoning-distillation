from PIL import Image
s=Image.new('RGB',(1400,3*456),'#dddddd')
for j,i in enumerate([1,2,3,4,5,6,7,8,9,10,11,31]):
 s.paste(Image.open('rev-%02d.png'%i).resize((349,453)),(350*(j%4),456*(j//4)))
s.save('all.png')
