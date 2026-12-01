#ifndef LABROB_REMOTE_COMMAND_HPP
#define LABROB_REMOTE_COMMAND_HPP

#include <Eigen/Core>

#include <FootstepPlannerCoop.hpp>

namespace labrob {

/**
 * Stato dei tasti per PLANNER_MODE::REMOTE_CONTROL.
 * Direzioni nel frame del robot (x avanti, y a sinistra).
 */
struct KeyboardInput {
  bool w = false;    ///< avanti
  bool a = false;    ///< sinistra
  bool s = false;    ///< indietro
  bool d = false;    ///< destra
  bool cw  = false;  ///< rotazione oraria
  bool ccw = false;  ///< rotazione antioraria

  bool isZero() const {
    return !w && !a && !s && !d && !cw && !ccw;
  }
};

/**
 * Mappa i tasti in un comando di velocità omnidirezionale.
 *
 * La direzione è la somma dei versori dei tasti premuti, normalizzata;
 * il modulo è scalato sull'ellisse (vx_max, vy_max), così il comando resta
 * dentro il box cinematico anche in diagonale. Tasti opposti si annullano.
 */
inline FootstepPlannerCoop::RemoteControlInput keyboardToCommand(
    const KeyboardInput& k,
    const FootstepPlannerCoop::RemoteLimits& lim)
{
  Eigen::Vector2d dir((k.w ? 1.0 : 0.0) - (k.s ? 1.0 : 0.0),
                      (k.a ? 1.0 : 0.0) - (k.d ? 1.0 : 0.0));

  FootstepPlannerCoop::RemoteControlInput cmd;
  if (dir.squaredNorm() > 0.0) {
    dir.normalize();
    cmd.vx = dir.x() * lim.vx_max;
    cmd.vy = dir.y() * lim.vy_max;
  }
  cmd.omega = (k.ccw ? lim.omega_max : 0.0) - (k.cw ? lim.omega_max : 0.0);
  return cmd;
}

} // end namespace labrob

#endif // LABROB_REMOTE_COMMAND_HPP
