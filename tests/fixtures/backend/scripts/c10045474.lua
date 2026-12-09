-- Test-only script for ADR 0013 stage 1a fixture P1-redirect, mounted at the alias-zero
-- original code 10045474: MyCard interpreter.cpp:72 and EDOPro interpreter.cpp:145 load
-- card_data::get_original_code(), so a script under 10045475 is never requested. A set normal
-- trap offered during the opponent's attack declaration retargets the attack to the alternate
-- monster at sequence 1, so MyCard writes a second MSG_ATTACK from Duel.ChangeAttackTarget
-- (libduel.cpp:1691-1699) after the normal one.
function c10045474.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_ACTIVATE)
	e:SetCode(EVENT_ATTACK_ANNOUNCE)
	e:SetCondition(c10045474.con)
	e:SetOperation(c10045474.op)
	c:RegisterEffect(e)
end
function c10045474.con(e,tp,eg,ep,ev,re,r,rp)
	local a=Duel.GetAttacker()
	return a and a:GetControler()~=tp
end
function c10045474.op(e,tp,eg,ep,ev,re,r,rp)
	-- The fixture's alternate is the opponent monster at sequence 1; require that exact legal
	-- target and let a failed ChangeAttackTarget leave no redirect frame (capture fails loud).
	local at=Duel.GetAttackTarget()
	local tc=Duel.GetFieldCard(tp,LOCATION_MZONE,1)
	if tc and tc~=at then
		Duel.ChangeAttackTarget(tc)
	end
end
