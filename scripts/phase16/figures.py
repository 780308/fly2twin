"""Rebuild the three numeric figures. Scene imagery and learned weights are never loaded."""
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from .recheck import E, TABLE, S, read, require, table

OUT = E/'figures'
INK, MUTED = '#142F49', '#51677A'
SEA, LIGHT, GOLD, RED, SKY = '#006E69', '#E2F2EF', '#EAB35B', '#B24236', '#3765A8'
LINE, PALE, WHITE = '#D6E1E9', '#F4F7FA', '#FFFFFF'
FONT = 'Noto Sans CJK SC'
plt.rcParams.update({'font.family':FONT, 'font.size':10, 'axes.unicode_minus':False})


class Sheet:
    """A fixed grid keeps the numeric labels and real IDs aligned across all panels."""
    def __init__(self, height, label, title, subtitle):
        self.fig = plt.figure(figsize=(11, .011*height), facecolor=WHITE)
        self.ax = self.fig.add_axes([0,0,1,1])
        self.ax.set(xlim=(0,1000), ylim=(height,0))
        self.ax.axis('off')
        self.rect(32,23,5,61,SEA)
        self.text(50,28,label,9.5,SEA,bold=True)
        self.text(49,56,title,17,INK,bold=True)
        self.text(50,82,subtitle,10,MUTED)

    def text(self,x,y,s,size=10,color=INK,align='left',bold=False):
        self.ax.text(x,y,str(s),size=size,color=color,ha=align,va='center',
                     fontweight='bold' if bold else 'normal',zorder=5)

    def rect(self,x,y,w,h,color):
        self.ax.add_patch(Rectangle((x,y),w,h,facecolor=color,linewidth=0,zorder=1))

    def line(self,x1,y1,x2,y2,color=LINE,w=.7,style='-'):
        self.ax.plot([x1,x2],[y1,y2],color=color,lw=w,ls=style,zorder=2,solid_capstyle='round')

    def dot(self,x,y,color,filled=True,area=45):
        self.ax.scatter(x,y,s=area,facecolor=color if filled else WHITE,edgecolor=color,
                        linewidth=1.6,zorder=4)

    def save(self, name):
        path = OUT/(name+'.png')
        self.fig.savefig(path,dpi=155,facecolor=WHITE,metadata={'Software':'Fly2Twin Phase XVI'})
        plt.close(self.fig)
        print(path, path.stat().st_size, 'bytes')


def loss(summary):
    queries = table(TABLE/'queries.csv.gz')
    legend = {'C':SEA, 'U-R':GOLD, 'N-U':SKY, 'R-C':RED}
    sheet = Sheet(633, '01    KING’S HALL     /     分段损失',
                  '前五没找对参考图，是原检索器在大厅的主要损失',
                  'AlexNet + 室内 LoFTR     ·     固定 M90 局部 RGB 和光轴深度     ·     每段 10 帧，每帧穷举 96 对')
    for x, color, name in [(34,SEA,'最终正确 C'),(197,GOLD,'库里可解但前五漏召回 U − R'),
                           (512,SKY,'整库无正确解 N − U'),(745,RED,'前五有解但选错 R − C')]:
        sheet.rect(x,109,12,12,color)
        sheet.text(x+19,115,name,9.8)
    for column,(run,segment,title) in enumerate([('dev_001','confirm','开发 · 旧查询'),
                                                  ('confirm_001','new','确认 · 新机位')]):
        left = 33 + 482*column
        sheet.text(left,153,title,12.7,INK,bold=True)
        sheet.text(left+442,153,run,9,MUTED,'right')
        for i in range(4):
            x = left+117+i*83
            sheet.text(x,183,segment+str(i),10,MUTED,'center')
        sheet.text(left+66,183,'C / 40',9.4,MUTED,'right')
        for j,(v,desc) in enumerate([('V00','原图'),('V10','远景'),('V01','填色'),('V11','联合')]):
            y = 204+87*j
            base = 'AlexNet_'+v+'_A_X'
            total = summary[run,base,'all']
            sheet.rect(left-3,y-4,450,78,LIGHT if j==3 else PALE)
            sheet.text(left+7,y+10,v,11,INK,bold=True)
            sheet.text(left+7,y+30,desc,9,MUTED)
            sheet.text(left+7,y+56,f"{total['C']} / 40",10.5,SEA,bold=True)
            for i in range(4):
                r = summary[run,base,segment+str(i)]
                x = left+117+i*83
                widths = [int(r[k]) for k in ('C','U_minus_R','N_minus_U','R_minus_C')]
                require(sum(widths)==10 and widths[2:]==[0,0], 'loss categories changed')
                cells = sorted((a['q'],a['loss']) for a in queries if a['run']==run and
                               a['tag']==base and a['segment']==segment+str(i))
                require([sum(c==label for _,c in cells) for label in legend]==widths, 'ID mismatch')
                for t,(q,category) in enumerate(cells):
                    require(q==f'{segment}{i}_{t:02d}_h018',q)
                    sheet.rect(x-36+t*7.2,y+15,7.2,23,legend[category])
                for t in range(1,10):
                    xx=x-36+7.2*t
                    sheet.line(xx,y+15,xx,y+38,WHITE,.6)
                sheet.text(x,y+54,f'{widths[0]} / 10',10,INK,'center',bold=True)
    sheet.line(33,557,964,557)
    sheet.text(34,577,'各段内按 00 至 09 顺序逐帧着色，下方为正确数。两批的整库无正确解、前五有解却选错均为 0 / 40。',10,INK)
    sheet.text(34,601,'开发 V11 剩下 2 帧都在 confirm3 段。两帧前五没有正确候选，均返回了错误位姿。',10,MUTED)
    sheet.save('loss')


def rank():
    case = read(TABLE/'cases.json')['confirm_001']['recovery']
    data = case['same_id']
    q = case['query']
    require(q=='new0_00_h018' and case['V11']['g']=='g000_h018',q)
    sheet = Sheet(666,'02    KING’S HALL     /     '+q,
                  '同一机位 g000 从第 52 名升到第 3 名，局部图和深度没变',
                  '确认集按 ID 排序的首个恢复例     ·     AlexNet + 室内 LoFTR     ·     选自 96 张参考图，机位均省略 _h018')
    sheet.dot(44,118,MUTED,False)
    sheet.text(59,118,'V00 原图',10,MUTED)
    sheet.dot(197,118,SEA)
    sheet.text(211,118,'V11 远景和填色',10,SEA)
    sheet.text(432,118,'横轴为排名，越靠左越早入围。第 5 名之后压缩刻度。',9.7,MUTED)
    def position(r):
        return 271+(r-1)*35 if r<=5 else 411+222*math.log(r/5)/math.log(96/5)
    for x,t in [(60,'机位'),(141,'V00'),(201,'V11'),(710,'距离 m'),(794,'转角 °'),(905,'同图对的求解')]:
        sheet.text(x,156,t,9.6,MUTED,'center',True)
    rows = sorted(data, key=lambda g:data[g]['rank_V11'])
    sheet.rect(252,177,position(5.5)-252,9*40,LIGHT)
    for tick in [1,2,3,4,5,10,20,40,96]:
        x = position(tick)
        sheet.text(x,156,tick,9.3,SEA if tick<=5 else MUTED,'center')
        sheet.line(x,177,x,537,LINE,.6)
    sheet.line(position(5.5),177,position(5.5),537,SEA,1,'--')
    for i,g in enumerate(rows):
        rec = data[g]
        y = 197+i*40
        before,after = rec['rank_V00'],rec['rank_V11']
        start, stop = position(before),position(after)
        won = g==case['V11']['g']
        correct = rec['state']=='CORRECT'
        color = SEA if correct else MUTED
        if won:
            sheet.rect(28,y-19,215,38,LIGHT)
            sheet.rect(652,y-19,318,38,LIGHT)
        sheet.text(60,y,g.split('_')[0],11.3,INK,'center',won)
        sheet.text(141,y,before,10.4,MUTED,'center')
        sheet.text(201,y,after,10.4,SEA,'center',True)
        sheet.line(start,y,stop,y,SEA if won else '#8CA4B6',2 if won else 1.2)
        sheet.dot(start,y,MUTED,False,84 if before==after else 43)
        sheet.dot(stop,y,SEA,True,16 if before==after else 43)
        sheet.text(710,y,f"{rec['geo_m']:.3f}",10.2,INK,'center',won)
        sheet.text(794,y,f"{rec['geo_deg']:.2f}",10.2,INK,'center',won)
        result = '正确 · 最终选中' if won else ('正确 · '+str(rec['inliers'])+' 内点' if correct else '无解')
        sheet.text(905,y,result,10,color,'center',correct)
        sheet.line(28,y+20,970,y+20)
    sheet.text(32,564,'V00 的前五均无解。V11 的 g016、g000 都能解对，g000 以 346 个内点胜过 286 个。',10.3,INK,bold=True)
    sheet.text(32,592,'距离、转角表示参考相机与查询的差。最终估计的位置误差为 1.31 cm，旋转误差为 0.49°。',10,MUTED)
    sheet.text(32,620,'表内列出两份前五的并集及首个可解机位。g007 位于五名之外，其解只用于离线归因。',10,MUTED)
    sheet.save('rank')


def selection(summary):
    rows = [('M36','原分层'),('G36','原几何'),('T36','原任务'),
            ('T36_random_13','随机换三站'),('T36_random_37','随机换三站'),('T36_random_73','随机换三站'),
            ('T36_directed','定向换三站'),('T36_direction','同基座改方向'),
            ('GQ36','配额几何'),('TQ36','配额任务'),('MQ18','分层抽样'),('GQ18','配额几何'),('TQ18','配额任务')]
    source = {}
    for suffix in ('','_quota36','_quota18'):
        for record in table(S/f'quality{suffix}.csv'):
            if record['segment']=='all' and record['height_cm']=='18':
                group = record['group']
                if group in source:
                    require(source[group]['q20']==record['q20'], 'changed repeat')
                source[group] = record
    sheet = Sheet(792,'03    ICL 客厅     /     开发集换点',
                  '补回三个低位站能修复覆盖，任务项没有增加正确帧',
                  '各组共 362 站     ·     每站只取一个高度     ·     AlexNet 原图自排 + 室内 LoFTR     ·     每组 40 个查询')
    for x,col,t in [(36,SKY,'低位 Q20'),(278,SEA,'定位正确'),(465,RED,'错解（含严重）'),(705,'#DFE6EA','无解')]:
        sheet.rect(x,113,12,12,col)
        sheet.text(x+20,119,t,10)
    for x,t in [(34,'组名'),(231,'干预'),(397,'Q20 / %'),(615,'自排 40 帧'),(795,'正确'),(860,'严格'),(931,'严重')]:
        sheet.text(x,158,t,9.7,MUTED,'left' if x==34 else 'center',True)
    def at(value):
        return 312+(value-70)*5.0
    for p in [70,80,90,100]:
        sheet.text(at(p),181,str(p),8.5,MUTED,'center')
    for p in [0,10,20,30,40]:
        sheet.text(527+5.6*p,181,str(p),8.5,MUTED,'center')
    for index,(key,desc) in enumerate(rows):
        y = 210+index*33+sum(13 for i in (3,8,10) if index>=i)
        if index in (3,8,10):
            sheet.line(31,y-23,966,y-23,'#B0C1CF')
        if key in ('T36_directed','GQ36','GQ18'):
            sheet.rect(27,y-16,943,32,LIGHT)
        item = source[key]
        require(int(item['reference'])==12260244,key)
        quality = 100*float(item['q20'])
        a = summary['low18_001' if key.endswith('18') else 'localize_001',key+'_own','all']
        sheet.text(34,y,key,9.6,INK,bold=key in ('GQ36','GQ18','T36_directed'))
        sheet.text(231,y,desc,9.5,MUTED,'center')
        sheet.line(at(70),y,at(100),y,LINE,1.6)
        sheet.line(at(70),y,at(quality),y,SKY,1.5)
        sheet.dot(at(quality),y,SKY,True,24)
        sheet.text(510,y,f'{quality:.2f}',9.2,SKY,'right')
        left = 527
        for k,col in [('C',SEA),('wrong',RED),('no_pose','#DFE6EA')]:
            width = int(a[k])*5.6
            sheet.rect(left,y-8,width,16,col)
            left += width
        for p in (10,20,30):
            sheet.line(527+5.6*p,y-8,527+5.6*p,y+8,WHITE,.7)
        for x,k in [(795,'C'),(860,'strict'),(931,'severe')]:
            v = int(a[k])
            sheet.text(x,y,v,10.5,RED if v and k=='severe' else INK,'center',k=='C' or bool(v and k=='severe'))
    sheet.line(31,677,966,677)
    sheet.text(33,704,'Q20 的分母为 12,260,244 个原场景有效像素。光轴深度误差不超过 20 cm 才计入，缺测算失败。',9.8,MUTED)
    sheet.text(33,732,'36 低位下，配额任务比配额几何少对 2 帧。18 低位下，dev3_05_h018 从无解变为严重错解。',10.1,INK,bold=True)
    sheet.text(33,759,'三次随机换站与定向组移出同三站。同基座探针只净换两站，18 低位探针还改变了空间分层。',9.8,MUTED)
    sheet.save('selection')


def main():
    OUT.mkdir(exist_ok=True)
    summary = {(r['run'],r['tag'],r['subset']):r for r in table(TABLE/'summary.csv')}
    loss(summary)
    rank()
    selection(summary)


if __name__=='__main__':
    main()
