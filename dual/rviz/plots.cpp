#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <deque>
#include <memory>
#include <vector>

#include <OgreFrameListener.h>
#include <OgreRoot.h>
#include <QComboBox>
#include <QDockWidget>
#include <QLabel>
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

namespace g1_dual_observer {
using Sample = std_msgs::msg::Float64MultiArray;
using Clock = std::chrono::steady_clock;
constexpr double history = 12.;
constexpr double rad_to_deg = 57.29577951308232;
const std::array<QColor,4> colors = {QColor("#50e2fa"), QColor("#bc9aff"),
                                     QColor("#ffba58"), QColor("#ff7180")};

class Dashboard : public QWidget {
 public:
  explicit Dashboard(QWidget* parent) : QWidget(parent) {
    setMinimumSize(310, 410);
    setAttribute(Qt::WA_OpaquePaintEvent);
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

  void select(int choice) { component_=choice; update(); }
  unsigned paints = 0;
  double paint_ms = 0.;

 protected:
  void paintEvent(QPaintEvent*) override {
    const auto start=Clock::now();
    QPainter p(this);
    p.fillRect(rect(), QColor("#19212c"));
    QFont label("Sans Serif"); label.setPixelSize(13); p.setFont(label);
    if (samples_.empty()) {
      p.setPen(Qt::white); p.drawText(rect(),Qt::AlignCenter,"Waiting for simulation");
      return;
    }
    const int height = this->height()/3;
    temporal(p,0,height,"Box force on wrists  (N)",
             {"Follower L","Follower R","Leader L","Leader R"},true);
    temporal(p,height,height,"Waist yaw  (deg)",{"Follower joint","CRG offset","Leader joint"},false);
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
    font.setBold(true); p.setFont(font); p.setPen(QColor("#eef3f6"));
    p.drawText(8,y+18,text);
    font.setBold(false); p.setFont(font);
  }

  double value(const std::vector<double>& d, bool force, size_t i) const {
    if (!force) return d[std::array<int,3>{3,2,4}[i]]*rad_to_deg;
    const double* f=&d[5+3*i];
    return component_ ? f[component_-1] : std::hypot(std::hypot(f[0],f[1]),f[2]);
  }

  void temporal(QPainter& p,int y,int h,const QString& name,const QStringList& series,bool force) {
    title(p,y,name);
    const int n=series.size();
    for (int i=0;i<n;++i) {
      const int col=i%2, row=i/2;
      const int x=9+col*(width()/2), top=y+34+row*15;
      p.setPen(QPen(colors[i],2));
      p.drawLine(x,top-4,x+13,top-4); p.setPen(Qt::white);
      p.drawText(x+17,top,series[i]);
    }
    const QRectF box(43,y+56,width()-53,h-80);
    if (box.height()<12) return;
    double lo=0., hi=force?.5:.2;
    const size_t stride=std::max<size_t>(1,samples_.size()/std::min(300,std::max(120,width())));
    const double end=std::max(history,samples_.back()->data[0]);
    std::array<QPolygonF,4> poly;
    for (size_t j=0;j<samples_.size();++j) {
      if (j%stride && j+1!=samples_.size()) continue;
      const auto& d=samples_[j]->data;
      for (int i=0;i<n;++i) {
        const double v=value(d,force,i);
        lo=std::min(lo,v); hi=std::max(hi,v);
        poly[i].append(QPointF(d[0],v));
      }
    }
    const double pad=.08*(hi-lo);
    hi+=pad; if(lo<0)lo-=pad;
    p.setPen(QColor("#91a3b2"));
    for (int i=0;i<=2;++i) {
      const double frac=i*.5;
      const double yy=box.bottom()-frac*box.height();
      p.setPen(QColor("#384654")); p.drawLine(QPointF(box.left(),yy),QPointF(box.right(),yy));
      p.setPen(QColor("#c1ccd3")); p.drawText(QRectF(0,yy-9,38,18),Qt::AlignRight|Qt::AlignVCenter,
                                                QString::number(lo+frac*(hi-lo),'f',1));
      const int xx=static_cast<int>(box.left()+frac*box.width());
      p.drawText(QRectF(xx-19,box.bottom()+2,38,15),Qt::AlignCenter,QString::number(end-history+frac*history,'f',0));
    }
    for (int i=0;i<n;++i) {
      for (auto& pt:poly[i]) pt=QPointF(box.left()+(pt.x()+history-end)*box.width()/history,
                                       box.bottom()-(pt.y()-lo)*box.height()/(hi-lo));
      p.setPen(QPen(colors[i],1)); p.drawPolyline(poly[i]);
    }
  }

  void plan(QPainter& p,int y,int h) {
    title(p,y,"Measured payload path  (top view)");
    p.setPen(QColor("#adbac9")); p.drawText(9,y+34,"Raw XY");
    p.setPen(QColor("#58ed99")); p.drawText(95,y+34,"4.2 s moving mean");
    const QRectF box(43,y+42,width()-55,h-71);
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
      p.setPen(QColor("#c1ccd3")); p.drawText(QRectF(s.x()-20,box.bottom()+1,40,14),Qt::AlignCenter,QString::number(x,'g',3));
    }
    for(double yy=std::ceil((ymid-yr)/grid)*grid; yy<=ymid+yr; yy+=grid) {
      const auto s=screen(QPointF(0,yy));
      p.setPen(QColor("#384654")); p.drawLine(QPointF(box.left(),s.y()),QPointF(box.right(),s.y()));
      p.setPen(QColor("#c1ccd3")); p.drawText(QRectF(0,s.y()-8,38,15),Qt::AlignRight,QString::number(yy,'g',3));
    }
    QPolygonF points; points.reserve(static_cast<int>(path_.size()));
    for (const auto& xy:path_) points.append(screen(xy));
    p.setPen(QPen(QColor("#adbac9"),1)); p.drawPolyline(points);
    p.setBrush(Qt::white); p.drawEllipse(points.first(),2.5,2.5);
    p.setBrush(QColor("#adbac9")); p.drawEllipse(points.last(),3.,3.);
    points.clear();
    for (const auto& xy:mean_path_) points.append(screen(xy));
    p.setPen(QPen(QColor("#58ed99"),2)); p.drawPolyline(points);
    p.setPen(QColor("#c1ccd3"));
    p.drawText(QRectF(0,y+h-15,width(),15),Qt::AlignCenter,"World X →, Y ↑  (cm, equal scale)");
  }

  std::deque<Sample::ConstSharedPtr> samples_;
  std::deque<QPointF> path_,mean_path_;
  std::deque<std::pair<double,QPointF>> history_xy_;
  QPointF xy_integral_;
  int component_ = 0;
};

class TransportPlots : public rviz_common::Panel, public Ogre::FrameListener {
 public:
  TransportPlots() {
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(2, 4, 2, 4);
    auto* choice = new QComboBox(this);
    choice->addItems({"Hand force magnitude", "World Fx", "World Fy", "World Fz"});
    layout->addWidget(choice);
    board_ = new Dashboard(this);
    layout->addWidget(board_,1);
    status_=new QLabel("Simulation time (s)",this);
    layout->addWidget(status_);
    connect(choice,QOverload<int>::of(&QComboBox::currentIndexChanged),board_,[this](int i){board_->select(i);});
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
            status_->setText(QString("Simulation  %1 s      ·      follower CRG %2")
                             .arg(t,0,'f',2).arg(sample->data[1]?"on":"off"));
            last_label_=t;
          }
          board_->observe(std::move(sample));
        });
    auto* timer = new QTimer(this);
    timer->setTimerType(Qt::PreciseTimer);
    connect(timer,&QTimer::timeout,this,[this]{executor_.spin_some(std::chrono::milliseconds(2));});
    timer->start(9);
    QTimer::singleShot(400,this,[this]{
      auto* win=qobject_cast<QMainWindow*>(window());
      if (!win) return;
      const qreal scale=win->devicePixelRatioF();
      auto* screen=win->windowHandle()->screen();
      const QSize desktop=screen->availableGeometry().size();
      const int w=std::min(int(1440/scale),desktop.width()-24);
      const int h=std::min(int(800/scale),desktop.height()-48);
      win->showNormal();
      win->resize(w,h);
      if (profile_) RCLCPP_INFO(node_->get_logger(),"RViz window %d x %d logical, display scale %.2f",w,h,scale);
      QList<QDockWidget*> docks;
      QList<int> sizes;
      for (auto* dock:win->findChildren<QDockWidget*>()) {
        if (dock->isAncestorOf(this)) { docks << dock; sizes << std::min(370,w/3); }
        else if (dock->windowTitle()=="Selection" || dock->windowTitle()=="Displays") dock->hide();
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
  rclcpp::Subscription<Sample>::SharedPtr subscription_;
  Dashboard* board_;
  QLabel* status_;
  double last_label_=-1.;
  bool profile_=false;
  Clock::time_point start_,last_;
  std::vector<double> intervals_;
  size_t frames_=0;
};
}  // namespace g1_dual_observer
PLUGINLIB_EXPORT_CLASS(g1_dual_observer::TransportPlots, rviz_common::Panel)
