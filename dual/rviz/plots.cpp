#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <deque>
#include <memory>
#include <limits>
#include <vector>

#include <OgreFrameListener.h>
#include <OgreRoot.h>
#include <QComboBox>
#include <QDockWidget>
#include <QLabel>
#include <QGuiApplication>
#include <QResizeEvent>
#include "../WindowLayout.hpp"
#include <QMainWindow>
#include <QScreen>
#include <QWindow>
#include <QPainter>
#include <QPainterPath>
#include <QTimer>
#include <QVBoxLayout>
#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rviz_common/panel.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/string.hpp>

namespace g1_dual_observer {
using Sample = std_msgs::msg::Float64MultiArray;
using Clock = std::chrono::steady_clock;
constexpr double history = 10.;
constexpr double rad_to_deg = 57.29577951308232;
const std::array<QColor,4> colors = {QColor("#50e2fa"), QColor("#bc9aff"),
                                     QColor("#ffba58"), QColor("#ff7180")};

class Dashboard : public QWidget {
 public:
  explicit Dashboard(QWidget* parent) : QWidget(parent) {
    setMinimumSize(300, 410);
    setAttribute(Qt::WA_OpaquePaintEvent);
    const QStringList choices={"Hand contact |F| (N)", "Hand contact Fx (N)", "Hand contact Fy (N)",
        "Hand contact Fz (N)", "Waist yaw (deg)", "Follower ZMP X (m)", "Follower ZMP Y (m)",
        "Leader ZMP X (m)", "Leader ZMP Y (m)"};
    for (int i=0;i<2;++i) {
      auto* selector = new QComboBox(this);
      QFont font=selector->font(); font.setPixelSize(17); font.setBold(true); selector->setFont(font);
      selector->addItems(choices);
      selector->setCurrentIndex(i==0 ? 0 : 4);
      connect(selector,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[this](int){update();});
      selector_[i]=selector;
    }
  }

  void observeZmp(Sample::ConstSharedPtr sample) {
    if (sample->data.size()!=9) return;
    const double t=sample->data[0];
    if (!zmp_samples_.empty() && t<=zmp_samples_.back()->data[0]) zmp_samples_.clear();
    zmp_samples_.push_back(std::move(sample));
    while (zmp_samples_.size()>2 && t-zmp_samples_.front()->data[0]>history) zmp_samples_.pop_front();
    if (selector_[0]->currentIndex()>=5 || selector_[1]->currentIndex()>=5) update();
  }

  void observe(Sample::ConstSharedPtr sample) {
    const auto& d = sample->data;
    if (d.size() != 19) return;
    if (!samples_.empty() && d[0] <= samples_.back()->data[0]) {
      samples_.clear();
      path_.clear();
      mean_path_.clear();
      history_xy_.clear();
      xy_integral_=QPointF();
    }
    const QPointF xy(d[17]*100, d[18]*100);
    if (path_.empty() || QLineF(path_.back(),xy).length() >= .20) {
      path_.push_back(xy);
      if (path_.size()>12000) path_.pop_front();
    }
    recordMean(d[0],xy);
    samples_.push_back(std::move(sample));
    while (samples_.size()>2 && d[0]-samples_.front()->data[0]>history) samples_.pop_front();
    update(); // Qt coalesces multiple distinct sensor arrivals into one paint.
  }

  unsigned paints = 0;
  double paint_ms = 0.;

 protected:
  void resizeEvent(QResizeEvent*) override {
    for (int i=0;i<2;++i) selector_[i]->setGeometry(0,i*(height()/3)+1,width(),28);
  }

  void paintEvent(QPaintEvent*) override {
    const auto start=Clock::now();
    QPainter p(this);
    p.fillRect(rect(),palette().window());
    QFont label("Sans Serif"); label.setPixelSize(13); p.setFont(label);
    if (samples_.empty()) {
      p.setPen(palette().windowText().color()); p.drawText(rect(),Qt::AlignCenter,"Waiting for simulation");
      return;
    }
    const int height = this->height()/3;
    for (int i=0;i<2;++i) temporal(p,i*height,height,selector_[i]->currentIndex());
    plan(p,height*2,this->height()-height*2);
    ++paints;
    paint_ms+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
  }

 private:
  void recordMean(double t, QPointF xy) {
    // Time-weighted window mean. Sampling frequency changes with wall load.
    constexpr double window=4.2;
    if (!history_xy_.empty()) {
      const auto& prev=history_xy_.back();
      xy_integral_+=(xy+prev.second)*(.5*(t-prev.first));
    }
    history_xy_.emplace_back(t,xy);
    const double cutoff=t-window;
    while (history_xy_.size()>1 && history_xy_[1].first<=cutoff) {
      auto a=history_xy_[0], b=history_xy_[1];
      xy_integral_-=(a.second+b.second)*(.5*(b.first-a.first));
      history_xy_.pop_front();
    }
    auto& a=history_xy_.front();
    if (t-a.first<window-1e-8) return;
    if (a.first<cutoff && history_xy_.size()>1) {
      const auto& b=history_xy_[1];
      double dt=cutoff-a.first;
      auto clipped=a.second+(b.second-a.second)*(dt/(b.first-a.first));
      xy_integral_-=(a.second+clipped)*(.5*dt);
      a={cutoff,clipped};
    }
    const auto mean=xy_integral_/window;
    if (mean_path_.empty() || QLineF(mean_path_.back(),mean).length()>=.1) {
      mean_path_.push_back(mean);
      if (mean_path_.size()>12000) mean_path_.pop_front();
    }
  }

  void title(QPainter& p, int y, const QString& text) const {
    QFont font=p.font();
    font.setBold(true); p.setFont(font); p.setPen(palette().windowText().color());
    p.drawText(8,y+18,text);
    font.setBold(false); p.setFont(font);
  }

  double value(const std::vector<double>& d, int signal, int i) const {
    if (signal<=3) {
      const double* f=&d[5+3*i];
      return signal ? f[signal-1] : std::hypot(std::hypot(f[0],f[1]),f[2]);
    }
    if (signal==4) return d[std::array<int,3>{3,2,4}[i]]*rad_to_deg;
    const int base=1+4*((signal-5)/2)+(signal-5)%2;
    return d[base+(i==0 ? 2 : 0)]; // planned, contact
  }

  void temporal(QPainter& p,int y,int h,int signal) {
    const bool zmp=signal>=5;
    const auto& data=zmp ? zmp_samples_ : samples_;
    const QStringList labels = zmp ? QStringList{"MPC ref","Contact"}
        : signal==4 ? QStringList{"Follower","CRG offset","Leader"}
                    : QStringList{"Follower L","Follower R","Leader L","Leader R"};
    const int n=labels.size();
    const QRectF box(43,y+34,width()-56,h-103);
    if (box.height()<10) return;
    p.fillRect(box,QColor("#202731"));
    if (data.empty()) return;
    const auto& latest=data.back()->data;
    const double end=latest[0];
    double lo=std::numeric_limits<double>::infinity(), hi=-lo;
    std::array<QPolygonF,4> lines;
    const size_t stride=std::max<size_t>(1,data.size()/std::min(300,std::max(120,width())));
    for (size_t j=0;j<data.size();++j) {
      if (j%stride && j+1!=data.size()) continue;
      const auto& d=data[j]->data;
      if (d[0] < end-history) continue;
      for (int i=0;i<n;++i) {
        const double v=value(d,signal,i);
        if (std::isfinite(v)) {lo=std::min(lo,v); hi=std::max(hi,v);}
        lines[i].append(QPointF(d[0],v));
      }
    }
    if (!std::isfinite(lo)) {lo=-.01; hi=.01;}
    if (!zmp) {lo=std::min(lo,0.);hi=std::max(hi,0.);}
    const double pad=std::max(zmp?.001:.08, .08*(hi-lo));
    lo-=pad; hi+=pad;
    const auto text=palette().windowText().color();
    for (int i=0;i<=2;++i) {
      const double frac=i*.5, yy=box.bottom()-frac*box.height(), xx=box.left()+frac*box.width();
      p.setPen(QPen(QColor("#596471"),0,Qt::DotLine));
      p.drawLine(QPointF(box.left(),yy),QPointF(box.right(),yy));
      p.drawLine(QPointF(xx,box.top()),QPointF(xx,box.bottom()));
      p.setPen(text);
      p.drawText(QRectF(0,yy-9,38,18),Qt::AlignRight|Qt::AlignVCenter,
                 QString::number(lo+frac*(hi-lo),'f',zmp?2:1));
      p.drawText(QRectF(xx-19,box.bottom()+2,38,15),Qt::AlignCenter,QString::number((frac-1)*history,'f',0));
    }
    for (int i=0;i<n;++i) {
      const bool reference=(zmp && i==0) || (signal==4 && i==1);
      const QColor color=reference ? QColor("#ffab52") :
          zmp || (signal==4 && i==0) ? QColor("#5cd5ed") :
          signal==4 ? QColor("#c6a9ff") : colors[i];
      p.setPen(QPen(color,1.8,reference?Qt::DashLine:Qt::SolidLine));
      QPainterPath line;
      bool move=true;
      for (const QPointF& pt:lines[i]) {
        if (!std::isfinite(pt.y())) {move=true; continue;}
        QPointF q(box.left()+(pt.x()+history-end)*box.width()/history,
                  box.bottom()-(pt.y()-lo)*box.height()/(hi-lo));
        if (move) line.moveTo(q); else line.lineTo(q);
        move=false;
      }
      p.drawPath(line);
      const int x=5+(i%2)*(width()/2), top=box.bottom()+32+(i/2)*17;
      p.setPen(QPen(color.darker(150),2.3,reference?Qt::DashLine:Qt::SolidLine));
      p.drawLine(x,top-4,x+14,top-4);
      p.setPen(text);
      const double val=value(latest,signal,i);
      const QString v=std::isfinite(val) ? QString::number(val,'f',zmp ? 3 : (signal==4 ? 2 : 1)) : QStringLiteral("—");
      p.drawText(x+18,top,labels[i]+"  "+v);
    }
  }

  void plan(QPainter& p,int y,int h) {
    title(p,y,"Payload path  ·  top view");
    p.setPen(palette().windowText().color()); p.drawText(9,y+34,"Raw XY");
    p.setPen(QColor("#177342")); p.drawText(95,y+34,"4.2 s moving mean");
    const QRectF box(43,y+42,width()-55,h-71);
    p.fillRect(box,QColor("#202731"));
    if (path_.empty() || box.height()<12) return;
    double minx=path_[0].x(),maxx=minx,miny=path_[0].y(),maxy=miny;
    for (const auto& xy:path_) {
      minx=std::min(minx,xy.x()); maxx=std::max(maxx,xy.x());
      miny=std::min(miny,xy.y()); maxy=std::max(maxy,xy.y());
    }
    const double scale=std::min(box.width()/std::max(6.,(maxx-minx)*1.12),
                                box.height()/std::max(6.,(maxy-miny)*1.12));
    auto screen=[&](QPointF xy){ return QPointF(box.center().x()+(xy.x()-(maxx+minx)/2)*scale,
                                                box.center().y()-(xy.y()-(maxy+miny)/2)*scale); };
    const double spacing=std::pow(10.,std::floor(std::log10(50./scale)));
    const double grid=spacing*(2.5*spacing*scale<35.?5.:2.);
    const double xmid=(minx+maxx)/2,ymid=(miny+maxy)/2;
    const double xr=box.width()/scale/2,yr=box.height()/scale/2;
    for(double x=std::ceil((xmid-xr)/grid)*grid; x<=xmid+xr; x+=grid) {
      const auto s=screen(QPointF(x,0));
      p.setPen(QColor("#384654")); p.drawLine(QPointF(s.x(),box.top()),QPointF(s.x(),box.bottom()));
      p.setPen(palette().windowText().color()); p.drawText(QRectF(s.x()-20,box.bottom()+1,40,14),Qt::AlignCenter,QString::number(x,'g',3));
    }
    for(double yy=std::ceil((ymid-yr)/grid)*grid; yy<=ymid+yr; yy+=grid) {
      const auto s=screen(QPointF(0,yy));
      p.setPen(QColor("#384654")); p.drawLine(QPointF(box.left(),s.y()),QPointF(box.right(),s.y()));
      p.setPen(palette().windowText().color()); p.drawText(QRectF(0,s.y()-8,38,15),Qt::AlignRight,QString::number(yy,'g',3));
    }
    QPolygonF points; points.reserve(static_cast<int>(path_.size()));
    for (const auto& xy:path_) points.append(screen(xy));
    p.setPen(QPen(QColor("#adbac9"),1)); p.drawPolyline(points);
    p.setBrush(Qt::white); p.drawEllipse(points.first(),2.5,2.5);
    p.setBrush(QColor("#adbac9")); p.drawEllipse(points.last(),3.,3.);
    points.clear();
    for (const auto& xy:mean_path_) points.append(screen(xy));
    p.setPen(QPen(QColor("#58ed99"),2)); p.drawPolyline(points);
    p.setPen(palette().windowText().color());
    p.drawText(QRectF(0,y+h-15,width(),15),Qt::AlignCenter,"World X →, Y ↑  (cm, equal scale)");
  }

  std::deque<Sample::ConstSharedPtr> samples_;
  std::deque<QPointF> path_,mean_path_;
  std::deque<std::pair<double,QPointF>> history_xy_;
  QPointF xy_integral_;
  std::deque<Sample::ConstSharedPtr> zmp_samples_;
  std::array<QComboBox*,2> selector_;
};

class TransportPlots : public rviz_common::Panel, public Ogre::FrameListener {
 public:
  TransportPlots() {
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(2, 4, 2, 4);
    board_ = new Dashboard(this);
    layout->addWidget(board_,1);
    auto* key=new QLabel(
        "<b>Feet</b> &nbsp;<b style='color:#aa2369'>Contact</b> &nbsp;"
        "<b style='color:#08738b'>WBC</b> &nbsp;<b style='color:#7942a5'>Estimate</b><br>"
        "<b>MPC</b> &nbsp;<b style='color:#8c6800'>ZMP</b> &nbsp;"
        "<b style='color:#16703e'>CoM</b> &nbsp;·&nbsp; "
        "<b style='color:#08738b'>Contact ZMP</b>",this);
    layout->addWidget(key);
    gait_=new QLabel("Waiting for gait phase",this);
    gait_->setTextFormat(Qt::PlainText);
    layout->addWidget(gait_);
    status_=new QLabel("Time (s) relative to now",this);
    layout->addWidget(status_);

  }

  ~TransportPlots() override {
    if (profile_ && Ogre::Root::getSingletonPtr()) Ogre::Root::getSingleton().removeFrameListener(this);
  }

  void onInitialize() override {
    rclcpp::NodeOptions options;
    options.use_global_arguments(false);
    node_ = std::make_shared<rclcpp::Node>("transport_plots", "/dual", options);
    executor_.add_node(node_);
    subscription_ = node_->create_subscription<Sample>(
        "/dual/plot_samples", rclcpp::SensorDataQoS().keep_last(8),
        [this](Sample::ConstSharedPtr sample) {
          if (sample->data.size()!=19) return;
          const double t=sample->data[0];
          if (t-last_label_>.12 || t<last_label_) {
            status_->setText(QString("Time (s) relative to now    ·    t = %1 s    ·    CRG %2")
                             .arg(t,0,'f',2).arg(sample->data[1]?"on":"off"));
            last_label_=t;
          }
          board_->observe(std::move(sample));
        });
    gait_subscription_ = node_->create_subscription<std_msgs::msg::String>(
        "/dual/gait_phase",rclcpp::QoS(1).transient_local(),
        [this](std_msgs::msg::String::ConstSharedPtr s){gait_->setText(QString::fromStdString(s->data));});
    zmp_subscription_ = node_->create_subscription<Sample>(
        "/dual/zmp_samples",rclcpp::SensorDataQoS().keep_last(8),
        [this](Sample::ConstSharedPtr s){board_->observeZmp(std::move(s));});
    auto* timer = new QTimer(this);
    timer->setTimerType(Qt::PreciseTimer);
    connect(timer,&QTimer::timeout,this,[this]{executor_.spin_some(std::chrono::milliseconds(2));});
    timer->start(9);
    QTimer::singleShot(400,this,[this]{
      auto* win=qobject_cast<QMainWindow*>(window());
      if (!win) return;
      const bool paired=qEnvironmentVariableIntValue("G1_DUAL_SIDE_BY_SIDE")==1;
      auto* screen=paired ? QGuiApplication::primaryScreen() : win->windowHandle()->screen();
      const qreal scale=screen->devicePixelRatio();
      const auto work=screen->availableGeometry();
      int w=std::min(int(1440/scale),work.width()-24);
      int h=std::min(int(800/scale),work.height()-48);
      win->showNormal();
      if (paired) {
        const auto bounds=transport::pairLayout(qRound(work.width()*scale),qRound(work.height()*scale));
        const auto frame=win->frameGeometry().size()-win->size();
        w=std::max(1,qRound(bounds.rightWidth/scale)-std::max(0,frame.width()));
        h=std::max(1,qRound(bounds.height/scale)-std::max(0,frame.height()));
        win->move(work.topLeft()+QPoint(qRound(bounds.rightX/scale),qRound(bounds.top/scale)));
      }
      win->resize(w,h);
      if (profile_) RCLCPP_INFO(node_->get_logger(),"RViz window %d x %d logical, display scale %.2f",w,h,scale);
      QList<QDockWidget*> docks;
      QList<int> sizes;
      for (auto* dock:win->findChildren<QDockWidget*>()) {
        if (dock->isAncestorOf(this)) { docks << dock; sizes << std::min(370,w/3); }
        else if (dock->windowTitle()=="Selection" || dock->windowTitle()=="Displays") {
          dock->show(); docks << dock; sizes << std::min(220,w/6);
        }
      }
      if (!docks.empty()) win->resizeDocks(docks,sizes,Qt::Horizontal);
    });
    profile_=qEnvironmentVariableIntValue("G1_REPORT_FPS")==1;
    if (profile_) {
      start_=last_=Clock::now();
      Ogre::Root::getSingleton().addFrameListener(this);
    }
  }

  bool frameEnded(const Ogre::FrameEvent&) override {
    const auto now=Clock::now();
    if (frames_++) intervals_.push_back(std::chrono::duration<double,std::milli>(now-last_).count());
    last_=now;
    const double elapsed=std::chrono::duration<double>(now-start_).count();
    if (elapsed>=5. && !intervals_.empty()) {
      std::sort(intervals_.begin(),intervals_.end());
      const size_t late=std::count_if(intervals_.begin(),intervals_.end(),[](double ms){return ms>1000./60;});
      RCLCPP_INFO(node_->get_logger(),"RViz render %.1f FPS, frame p95 %.2f ms, >16.67 ms %zu/%zu; live plot paints %.1f/s, paint CPU %.2f ms",
                  frames_/elapsed,intervals_[static_cast<size_t>(.95*(intervals_.size()-1))],
                  late,intervals_.size(),board_->paints/elapsed,board_->paint_ms/std::max(1u,board_->paints));
      intervals_.clear(); frames_=0; board_->paints=0; board_->paint_ms=0.; start_=now;
    }
    return true;
  }

 private:
  rclcpp::Node::SharedPtr node_;
  rclcpp::executors::SingleThreadedExecutor executor_;
  rclcpp::Subscription<Sample>::SharedPtr subscription_,zmp_subscription_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr gait_subscription_;
  Dashboard* board_;
  QLabel *status_, *gait_;
  double last_label_=-1.;
  bool profile_=false;
  Clock::time_point start_,last_;
  std::vector<double> intervals_;
  size_t frames_=0;
};
}  // namespace g1_dual_observer
PLUGINLIB_EXPORT_CLASS(g1_dual_observer::TransportPlots, rviz_common::Panel)
